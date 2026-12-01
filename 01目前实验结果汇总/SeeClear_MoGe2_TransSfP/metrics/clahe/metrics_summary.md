# SeeClear + MoGe-2 vs MoGe-2 on TransSfP held-out real

Frames: 299  |  convention: signs 1,-1,-1

| method | object | frames | mean | median | RMSE | acc@11.25 | acc@22.5 | acc@30 |
|---|---|---|---|---|---|---|---|---|
| moge2 | hemi-sphere-big | 14 | 53.51 | 50.81 | 59.28 | 2.8 | 10.6 | 18.1 |
| moge2 | hemi-sphere-small | 16 | 48.26 | 47.59 | 53.97 | 4.7 | 16.2 | 26.1 |
| moge2 | bird-back | 53 | 37.85 | 34.79 | 43.12 | 7.7 | 26.7 | 41.0 |
| moge2 | cat-back | 45 | 24.30 | 22.27 | 28.62 | 16.6 | 51.2 | 72.0 |
| moge2 | cat-front | 46 | 24.28 | 21.29 | 29.23 | 20.2 | 54.1 | 71.6 |
| moge2 | tiny-cup | 61 | 21.11 | 17.27 | 27.35 | 27.8 | 67.5 | 81.6 |
| moge2 | tiny-cup-edges | 64 | 20.06 | 16.21 | 25.93 | 29.2 | 70.0 | 83.1 |
| moge2 | ALL | 299 | 27.79 | 24.71 | 33.24 | 19.3 | 50.9 | 65.8 |
| moge2+seeclear | hemi-sphere-big | 14 | 49.44 | 43.69 | 56.31 | 3.8 | 14.6 | 25.7 |
| moge2+seeclear | hemi-sphere-small | 16 | 46.19 | 41.65 | 53.03 | 4.3 | 18.5 | 31.6 |
| moge2+seeclear | bird-back | 53 | 35.05 | 33.65 | 38.45 | 4.5 | 22.2 | 41.0 |
| moge2+seeclear | cat-back | 45 | 21.77 | 18.13 | 27.02 | 25.6 | 63.0 | 77.8 |
| moge2+seeclear | cat-front | 46 | 24.22 | 19.77 | 29.96 | 25.0 | 56.5 | 70.3 |
| moge2+seeclear | tiny-cup | 61 | 17.56 | 13.70 | 24.28 | 39.9 | 79.6 | 88.9 |
| moge2+seeclear | tiny-cup-edges | 64 | 19.16 | 15.71 | 24.98 | 32.6 | 72.0 | 85.2 |
| moge2+seeclear | ALL | 299 | 25.69 | 22.17 | 31.27 | 24.0 | 55.4 | 69.1 |
