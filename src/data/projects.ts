export interface Project {
  name: string;
  lang: string;
  url: string;
  description: string;
  tags: string[];
}

export const projects: Project[] = [
  {
    name: 'Tesserae',
    lang: 'OCaml, CUDA',
    url: 'https://github.com/SycamoreQ/tesserae',
    description:
      'A native OCaml DSL for writing high-performance GPU kernels (GEMM, convolutions, etc.) targeting NVIDIA CUDA via NVRTC. Tesserae lets you express kernels in a typed, functional style, then compiles them to PTX and launches them on the device without leaving the OCaml runtime. Currently a benchmarked Blackwell kernel achieves 1.5 TFLOP/s. ',
    tags: ['ocaml', 'compilers', 'gpu', 'cuda'],
  },
  {
    name: 'axiom',
    lang: 'Rust, C++',
    url: 'https://github.com/SycamoreQ/axiom',
    description:
      'A high-performance large language model inference engine built in Rust built entirely for Apple Silicon which means that Axiom has a set of MSL kernels along with a custom Metal Allocator and kernel dispatch/runtime. Axiom has hosted and optimized for the LLaMA model families with support for grouped-query attention, Mixture-of-Experts with speculative decoding. A Llama3.2 1B model was hosted and achieved around 40 tok/s which is 75-80% of vLLM-MLX upon benchmarking',
    tags: ['rust', 'Apple Metal', 'LLM Inference'],
  },
  {
    name: 'cellc',
    lang: 'C',
    url: 'https://github.com/SycamoreQ/cellc',
    description:
      'cellc is a container runtime from scratch in C ',
    tags: ['linux', 'C'],
  },

  {
    name: 'seraph',
    lang: 'ARM neon assembly, C, OCaml',
    url: 'https://github.com/SycamoreQ/seraph',
    description:
      'Seraph is a kernel library for ARM neon assembly, along with a benchmark pipeline',
    tags: ['OCaml', 'arm', 'C'],
  },

  {
    name: 'Lattice',
    lang: 'C++',
    url: 'https://github.com/SycamoreQ/lattice',
    description:
      'Lattice is a Query Engine in C++',
    tags: ['C++', 'database', 'distributed systems'],
  }
];
