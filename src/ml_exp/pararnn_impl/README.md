# Independent Implementation of ParaRNN (ICLR 2026) Core Architecture with Leaky Tanh

Full 3 Part write up for this [here](https://me.suvijakv.dev/posts/parallel-rnn/part-1/)

## Performance improvements

- **7x** faster training time on average, up to _9.6x_
- Near identical loss (< 0.00004 difference) to sequential implementation
- Only 18% increase in peak VRAM allocation

#### **7x** faster training time on average, up to _9.6x_

![Throughput graph comparing sequential RNN to ParaRNN](https://me.suvijakv.dev/resources/parallel-rnn/pngs/throughput-2.png)

#### Average of 18% increase in memory consumption

![Memory graph comparing sequential RNN to ParaRNN](https://me.suvijakv.dev/resources/parallel-rnn/pngs/memory-1.png)

#### Negligible loss

![Memory graph comparing sequential RNN to ParaRNN](https://me.suvijakv.dev/resources/parallel-rnn/pngs/loss-2.png)

## Drawbacks compared to sequential RNNs

- Only works on block-diagonal or diagonal matrices. Dense matrices scales too fast with sequence length (O(n^3) compute and O(n^2) memory)

## Core techniques required

- Parallel associative prefix scan
- Custom autograd functions to avoid maintain graphs during approximation iteration
