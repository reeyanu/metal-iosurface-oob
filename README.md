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
