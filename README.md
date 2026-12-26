# metal iosurface oob

OOB read in Metal compute shaders via IOSurface VA amplification.
Fixed in iOS 27.3. MIT license.

An IOSurface made with compressed tiles and a large
`IOSurfacePlaneHeaderRegionBytesPerSlice` (1 GB per slice, 4 slices) still only
backs 64 KB of physical pages, but the GPU mapping ends up way bigger. Wrap the
surface base in an `MTLBuffer` with `newBufferWithBytesNoCopy:`, index past the
length from a compute shader and you read adjacent GPU memory. Works from a
plain app sandbox, no entitlements.

Tested on iPhone 15 Pro (iOS 26.1), iPhone 17 Pro (26.6.1), iPhone 11 (27.3b)
and an M1 Pro mac (26.6.2). Fixed build: iPhone 11, iOS 27.3b2 24C5049f. There the
mapping ends exactly at the buffer length and the first read past it gives
`kIOGPUCommandBufferCallbackErrorPageFault`, see `evidence/`.

The PoC here only reads. The original bug is an OOB access, so writes to GPU were
possible too, but that part stays out of this repo.

## more

- `poc/gpu_oob_poc.m` — full read/write: raw OOB probes past the buffer end, page
  scan, cross-object write from the surface into a neighboring `MTLBuffer`
  (verified from GPU and CPU), controlled 16-dword write. All writes are restored
  before exit.
- `poc/gpu_pt_redirect_poc.m` — the window also maps the live GPU page-table pages
  of the calling process' own context. Diffs the window around a fresh allocation
  to find the PT page (leaks a live physical address), then overwrites the PTE with
  physical addresses from neighboring PT pages and pushes GPU traffic through the
  redirected mapping. Shows display artifacts and `gpuEvent` / `BIF0 page fault`
  reports at attacker-chosen addresses. PTE restored after each redirect, GPU
  restarts cleanly, no panic. Confirmed on iPhone 15 Pro, iOS 26.1.

Turning the PT redirect into kernel read/write is an open problem. If you get
there, report it to Apple.

## build

```bash
clang -arch arm64 -isysroot $(xcrun --sdk iphoneos --show-sdk-path) \
  -miphoneos-version-min=17.0 -fobjc-arc \
  -framework Metal -framework IOSurface -framework Foundation \
  -framework CoreFoundation -O2 -o poc poc/poc.m
```

for macOS drop the isysroot/version-min flags.

Vulnerable build prints the readable page count past the buffer end, fixed
build prints the fault and exits. Note that after the first page fault the
queue rejects further submissions, that is normal.
