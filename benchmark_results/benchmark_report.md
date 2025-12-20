# CT Reconstruction Benchmark Report

Generated on: 2025-12-21 00:34:27

| Geometry   | Library    |   Proj Time (ms) |   Recon Time (ms) |   Total Time (ms) |   PSNR (dB) | Note      |
|:-----------|:-----------|-----------------:|------------------:|------------------:|------------:|:----------|
| Parallel   | Tactomo    |             2.00 |              1.20 |              3.20 |       43.87 |           |
| Parallel   | ASTRA_CUDA |             5.20 |             15.44 |             20.64 |       43.96 |           |
| Parallel   | ODL+ASTRA  |             2.40 |             93.07 |             95.47 |       43.42 |           |
| Parallel   | ASTRA_CPU  |           809.27 |            804.82 |           1614.09 |       42.36 | Reference |
| FanBeam    | Tactomo    |             2.20 |              1.51 |              3.71 |       43.93 |           |
| FanBeam    | ASTRA_CUDA |             6.23 |             21.94 |             28.17 |       43.27 |           |
| FanBeam    | ODL+ASTRA  |             3.00 |            175.91 |            178.91 |       43.23 |           |
| FanBeam    | ASTRA_CPU  |          1326.32 |           1453.23 |           2779.55 |       42.26 | Reference |
| ConeBeam   | Tactomo    |          1890.23 |           1544.58 |           3434.81 |       42.56 |           |
| ConeBeam   | ASTRA_CUDA |          4572.15 |           8897.32 |          13469.47 |       43.56 |           |