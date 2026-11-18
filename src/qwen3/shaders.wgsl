// Qwen3 compute kernels. Every entry point shares one bind group layout:
//   @binding(0) P   per-op constants (meaning depends on the kernel)