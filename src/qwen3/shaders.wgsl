// Qwen3 compute kernels. Every entry point shares one bind group layout:
//   @binding(0) P   per-op constants (meaning depends on the kernel)
//   @binding(1) D   per-token dynamic values: pos, token