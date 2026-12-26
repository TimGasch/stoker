// Sizes of the two Qwen 4 geometries: 35B-A3B and, with FN, Qwen3.8 Flash Next.
// One subgroup of 64 lanes covers an embedding: every lane owns VPL neighbouring values; with FN only the first 40 lanes work.
#ifdef FN
#define DN 2560                 // embedding
#define VPL 64
#define ON(l) ((l) < 40u)
#define EXN 512                 // experts per layer
#define USED 10                 // experts per token
#define FF 640                  // width of an expert
#define FFB 24                  // blocks of 32 in the padded input of a down projection
#else
#define DN 2048
#define VPL 32
#define ON(l) true
#define EXN 256
#define USED 8
#define FF 512
#define FFB 16
#endif
