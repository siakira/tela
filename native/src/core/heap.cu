#include "core/heap.h"

#include <cuda.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"

namespace h3 {
namespace {

struct Driver {
  CUresult(CUDAAPI* get_error_name)(CUresult, const char**) = nullptr;
  CUresult(CUDAAPI* mem_create)(CUmemGenericAllocationHandle*, std::size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult(CUDAAPI* mem_map)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult(CUDAAPI* mem_release)(CUmemGenericAllocationHandle) = nullptr;
  CUresult(CUDAAPI* mem_set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_unmap)(CUdeviceptr, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_address_free)(CUdeviceptr, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_get_granularity)(std::size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
  CUresult(CUDAAPI* mem_address_reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr, unsigned long long) = nullptr;
};

const Driver& driver() {
  static const Driver api = [] {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    if (!lib) throw std::runtime_error("Heap: cannot load nvcuda.dll");
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(lib, sym));
      if (!fn) throw std::runtime_error(std::string("Heap: missing CUDA driver symbol ") + sym);
    };
#else
    void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) throw std::runtime_error("Heap: cannot load libcuda.so.1");
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(lib, sym));
      if (!fn) throw std::runtime_error(std::string("Heap: missing CUDA driver symbol ") + sym);
    };
#endif
    Driver d;
    load(d.get_error_name, "cuGetErrorName");
    load(d.mem_create, "cuMemCreate");
    load(d.mem_map, "cuMemMap");
    load(d.mem_release, "cuMemRelease");
    load(d.mem_set_access, "cuMemSetAccess");
    load(d.mem_unmap, "cuMemUnmap");
    load(d.mem_address_free, "cuMemAddressFree");
    load(d.mem_get_granularity, "cuMemGetAllocationGranularity");
    load(d.mem_address_reserve, "cuMemAddressReserve");
    return d;
  }();
  return api;
}

void check_driver(CUresult result, const char* what, int device = -1) {
  if (result == CUDA_SUCCESS) return;
  if (result == CUDA_ERROR_OUT_OF_MEMORY) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
    throw std::runtime_error(oom_message(dev, std::string("Heap: ") + what));
  }
  const char* name = "unknown error";
  driver().get_error_name(result, &name);
  throw std::runtime_error(std::string("Heap: ") + what + " failed: " + name);
}

CUmemAllocationProp device_prop(int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

CUmemGenericAllocationHandle map_pages(std::uintptr_t address, std::size_t size, int device) {
  const Driver& cu = driver();
  const CUmemAllocationProp prop = device_prop(device);
  CUmemGenericAllocationHandle handle = 0;
  check_driver(cu.mem_create(&handle, size, &prop, 0), "physical allocation", device);
  CUresult result = cu.mem_map(CUdeviceptr(address), size, 0, handle, 0);
  if (result != CUDA_SUCCESS) { cu.mem_release(handle); check_driver(result, "map"); }
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  result = cu.mem_set_access(CUdeviceptr(address), size, &access, 1);
  if (result != CUDA_SUCCESS) {
    cu.mem_unmap(CUdeviceptr(address), size);
    cu.mem_release(handle);
    check_driver(result, "access");
  }
  return handle;
}

void unmap_pages_nothrow(std::uintptr_t base, std::vector<unsigned long long>& handles,
                         const std::vector<std::size_t>& sizes) noexcept {
  if (handles.empty()) return;
  const Driver& cu = driver();
  (void)cudaDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before cuMemUnmap
  std::size_t at = 0;
  for (std::size_t i = 0; i < handles.size(); ++i) {
    cu.mem_unmap(CUdeviceptr(base + at), sizes[i]);
    cu.mem_release(CUmemGenericAllocationHandle(handles[i]));
    at += sizes[i];
  }
  handles.clear();
}

}

Heap::~Heap() noexcept {
  unmap_pages_nothrow(base_, handles_, sizes_);
  host_.reset();
  if (base_ != 0) driver().mem_address_free(CUdeviceptr(base_), reserved_);
}

void Heap::ensure_reserved() {
  if (base_ != 0) return;
  const Driver& cu = driver();
  CUDA_CHECK(cudaGetDevice(&device_));
  const CUmemAllocationProp prop = device_prop(device_);
  check_driver(cu.mem_get_granularity(&granularity_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));

  constexpr std::size_t min_va = std::size_t(48) << 30;
  reserved_ = round_up(std::max(total, min_va), granularity_);
  CUdeviceptr address = 0;
  check_driver(cu.mem_address_reserve(&address, reserved_, granularity_, 0, 0), "address reserve");
  base_ = std::uintptr_t(address);
}

void Heap::apply_pin_tail(std::size_t from_bytes, std::size_t end) {
  host_->unpin();
  host_pin_from_ = k_no_tail;
  host_pin_end_ = 0;
  const std::size_t want_bytes = end - from_bytes;
  const std::size_t avail = os::host_mem_available_bytes();
  if (avail > 0 && want_bytes > avail) {
    perf::state().note("heap_host_pageable", "low_host_ram");
    return;
  }
  if (!host_->pin(from_bytes, want_bytes)) {
    perf::state().note("heap_host_pageable", "cudaHostRegister_fallback");
    return;
  }
  host_pin_from_ = from_bytes;
  host_pin_end_ = end;
}

void Heap::ensure_host(std::size_t bytes, std::size_t pin_from_bytes) {
  if (!host_ || bytes > host_->size()) {
    // The shadow spans the whole model because offsets mirror the device VA, but only [pin_from, end) is ever
    // page-locked: the head belongs to blocks that stay resident and never holds a byte. Charging the whole
    // span against free RAM rejects hosts that pin the tail perfectly well, so let the allocation decide and
    // leave the pin to apply_pin_tail(), which degrades to pageable when the pinned span does not fit.
    auto next = Pinned::unpinned(bytes);
    if (host_) {
      if (host_valid_ && used_ > 0) {
        std::memcpy(next->data(), host_->data(), used_);
      } else if (tail_start_ < used_) {
        std::memcpy(next->data() + tail_start_, host_->data() + tail_start_, used_ - tail_start_);
      }
    }
    host_ = std::move(next);
    host_pin_from_ = k_no_tail;
    host_pin_end_ = 0;
  }
  host_reserved_ = std::max(host_reserved_, bytes);
  if (pin_from_bytes == k_no_tail) return;
  const std::size_t target_end = std::max(used_, host_reserved_);
  if (pin_from_bytes >= target_end) {
    host_->unpin();
    host_pin_from_ = k_no_tail;
    host_pin_end_ = 0;
    return;
  }
  if (host_pin_from_ != pin_from_bytes || host_pin_end_ < target_end) {
    apply_pin_tail(pin_from_bytes, target_end);
  }
}

void Heap::reserve_host(std::size_t bytes, std::size_t pin_from_bytes) {
  if (bytes > 0) ensure_host(bytes, pin_from_bytes);
}

void Heap::pin_host_tail(std::size_t from_bytes) {
  if (!host_) {
    host_pin_from_ = k_no_tail;
    host_pin_end_ = 0;
    return;
  }
  const std::size_t end = used_ > 0 ? used_ : host_reserved_;
  if (from_bytes >= end) {
    host_->unpin();
    host_pin_from_ = k_no_tail;
    host_pin_end_ = 0;
    return;
  }
  if (host_pin_from_ == from_bytes && host_pin_end_ == end) return;
  apply_pin_tail(from_bytes, end);
}

void Heap::unpin_host() noexcept {
  if (!host_) return;
  host_->unpin();
  host_pin_from_ = k_no_tail;
  host_pin_end_ = 0;
}

void* Heap::alloc(std::size_t bytes, std::size_t align) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (is_parked_ || handles_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap: alloc while parked or partially unmapped");
  ensure_reserved();

  const std::size_t offset = round_up(base_ + used_, align) - base_, end = offset + bytes;
  if (end > reserved_) throw std::bad_alloc();
  if (end > mapped_) {
    const std::size_t size = round_up(end - mapped_, granularity_);
    handles_.push_back(map_pages(base_ + mapped_, size, device_));
    sizes_.push_back(size);
    mapped_ += size;
    virtual_mapped_ += size;
  }
  used_ = end;
  host_valid_ = false;
  return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc_unmapped(std::size_t bytes, std::size_t align) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (is_parked_) throw std::logic_error("Heap: alloc_unmapped while parked");
  ensure_reserved();
  const bool starting_tail = (tail_start_ == k_no_tail);
  if (starting_tail && handles_.size() < sizes_.size())
    throw std::logic_error("Heap: alloc_unmapped on partially unmapped heap");
  const std::size_t cur_used = starting_tail ? mapped_ : used_;
  const std::size_t offset = round_up(base_ + cur_used, align) - base_, end = offset + bytes;
  if (end > reserved_) throw std::bad_alloc();
  const std::size_t pin_from = starting_tail ? mapped_ : tail_start_;
  ensure_host(end, pin_from);
  if (starting_tail) tail_start_ = mapped_;
  if (end > virtual_mapped_) {
    const std::size_t size = round_up(end - virtual_mapped_, granularity_);
    sizes_.push_back(size);
    virtual_mapped_ += size;
  }
  used_ = end;
  return reinterpret_cast<void*>(base_ + offset);
}

void Heap::align_granularity() {
  if (is_parked_) throw std::logic_error("Heap: align_granularity while parked");
  if (handles_.size() < sizes_.size() && tail_start_ == k_no_tail)
    throw std::logic_error("Heap: align_granularity while partially unmapped");
  if (used_ == 0) return;

  used_ = virtual_mapped_;
  if (tail_start_ == k_no_tail) host_valid_ = false;
}

void Heap::reset() {
  if (!handles_.empty()) {
    CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: cold VMM teardown before cuMemUnmap
    const Driver& cu = driver();
    std::size_t at = 0;
    for (std::size_t i = 0; i < handles_.size(); ++i) {
      cu.mem_unmap(CUdeviceptr(base_ + at), sizes_[i]);
      cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
      at += sizes_[i];
    }
    handles_.clear();
  }
  sizes_.clear();
  mapped_ = virtual_mapped_ = used_ = 0;
  tail_start_ = k_no_tail;
  host_.reset();
  host_reserved_ = 0;
  host_pin_from_ = k_no_tail;
  host_pin_end_ = 0;
  is_parked_ = false;
  host_valid_ = false;
}

const std::byte* Heap::host_at(std::size_t offset) const {
  if (!host_ || offset > used_ || (!host_valid_ && offset < tail_start_))
    throw std::logic_error("Heap: host_at requires a valid host snapshot");
  return host_->data() + offset;
}

std::byte* Heap::host_mut_at(std::size_t offset) {
  if (!host_ || offset > host_->size() || offset < tail_start_)
    throw std::logic_error("Heap: host_mut_at requires an offset inside the unmapped host tail");
  return host_->data() + offset;
}

void Heap::set_resident(std::size_t keep_bytes, cudaStream_t stream) {
  if (used_ == 0) {
    is_parked_ = false;
    return;
  }
  const std::size_t target = std::min(used_, keep_bytes);
  std::size_t keep_chunks = 0, target_mapped = 0;
  while (keep_chunks < sizes_.size() && target_mapped < target) target_mapped += sizes_[keep_chunks++];
  const std::size_t cur = handles_.size();
  if (cur == keep_chunks) {
    is_parked_ = (mapped_ == 0 && used_ > 0);
    return;
  }
  const Driver& cu = driver();
  if (keep_chunks < cur) {
    if (!host_valid_) {
      if (cur < sizes_.size() && tail_start_ > mapped_)
        throw std::logic_error("Heap: cannot snapshot partially unmapped heap");
      if (host_ != nullptr && host_->is_pinned()) CUDA_CHECK(cudaStreamSynchronize(stream));
      ensure_host(used_, target_mapped);
      const std::size_t snap_bytes = std::min(mapped_, used_);
      if (snap_bytes > 0)
        CUDA_CHECK(cudaMemcpyAsync(host_->data(), reinterpret_cast<void*>(base_), snap_bytes, cudaMemcpyDeviceToHost,
                                   stream));
      host_valid_ = true;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::size_t at = target_mapped;
    for (std::size_t i = keep_chunks; i < cur; ++i) {
      cu.mem_unmap(CUdeviceptr(base_ + at), sizes_[i]);
      cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
      at += sizes_[i];
    }
    handles_.resize(keep_chunks);
    mapped_ = target_mapped;
    pin_host_tail(mapped_);
  } else {
    const std::size_t old_mapped = mapped_;
    if (!host_ || (!host_valid_ && old_mapped < tail_start_))
      throw std::logic_error("Heap: cannot restore without a valid host snapshot");
    std::size_t at = old_mapped;
    try {
      for (std::size_t i = cur; i < keep_chunks; ++i) {
        handles_.push_back(map_pages(base_ + at, sizes_[i], device_));
        at += sizes_[i];
      }
    } catch (...) {
      std::size_t undo = old_mapped;
      for (std::size_t i = cur; i < handles_.size(); ++i) {
        cu.mem_unmap(CUdeviceptr(base_ + undo), sizes_[i]);
        cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
        undo += sizes_[i];
      }
      handles_.resize(cur);
      throw;
    }
    mapped_ = at;
    const std::size_t copy_end = std::min(mapped_, used_);
    if (copy_end > old_mapped) {
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + old_mapped),
                                 host_->data() + old_mapped, copy_end - old_mapped,
                                 cudaMemcpyHostToDevice, stream));
    }
    if (host_) {
      if (mapped_ >= used_) {
        if (host_->is_pinned()) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          host_->unpin();
        }
        host_pin_from_ = k_no_tail;
        host_pin_end_ = 0;
      } else if (host_pin_from_ != mapped_ || host_pin_end_ != used_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        pin_host_tail(mapped_);
      }
    }
  }
  is_parked_ = (mapped_ == 0 && used_ > 0);
}

void Heap::park(cudaStream_t stream) { set_resident(0, stream); }

void Heap::restore(cudaStream_t stream) { set_resident(used_, stream); }

}
