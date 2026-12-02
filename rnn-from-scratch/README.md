# RNN from scratch: can it forecast volatility?

A recurrent neural network written in NumPy, with backpropagation through time derived by hand, tested on one practical question: can it forecast stock market volatility better than HAR, the standard simple model?

With only the daily volatility as input, the RNN ties HAR. Given the same three inputs as HAR, it is about 2% better on both metrics in both markets I tested. The gap is small, and I have not tested whether it is statistically significant.

The repo has two notebooks.

- `01_micrograd_lecture.ipynb` is my work following Andrej Karpathy's micrograd lecture: a small automatic differentiation engine, then a neuron, a layer and an MLP built on it.
- `02_rnn_volatility.ipynb` is the project. It starts with a matrix-form network, builds the RNN and its backward pass following the derivation in the guide by Har Ashish Arora and Dhairya Kuchhal, and runs a few small experiments from that guide. The volatility test on the S&P 500 and the NIFTY 50 is my own extension.

## Results

The task is to forecast the next 5 days of volatility from past volatility. Lower is better for both metrics. Test period is 2020 onward (1,502 days for the S&P 500, 1,480 for the NIFTY 50).

S&P 500:

| Model | Test MSE (log) | Test QLIKE |
|---|---|---|
| Naive, last day | 0.9182 | 0.5150 |
| Naive, last week | 0.6055 | 0.3503 |
| HAR | 0.4857 | 0.2877 |
| RNN, daily input only (5 seeds) | 0.4891 ± 0.0096 | 0.2905 ± 0.0079 |
| RNN, same 3 inputs as HAR, tuned (5 seeds) | 0.4770 ± 0.0026 | 0.2809 ± 0.0019 |

NIFTY 50, with the RNN settings chosen on the S&P 500 validation data and not changed:

| Model | Test MSE (log) | Test QLIKE |
|---|---|---|
| Naive, last day | 0.9017 | 0.5057 |
| Naive, last week | 0.5190 | 0.2983 |
| HAR | 0.3974 | 0.2554 |
| RNN, 3 inputs (5 seeds) | 0.3871 ± 0.0097 | 0.2509 ± 0.0041 |

What I take from this:

- Both models follow the slow rises and falls of volatility. Both under-predict sudden spikes such as March 2020, which is expected because a spike comes from news, not from past volatility.
- With only the daily value as input, the RNN ties HAR. HAR already uses three inputs (daily, weekly and monthly averages), so the fair comparison is the RNN with the same three.
- With the same inputs the RNN is slightly ahead on every number in both markets. On the NIFTY the gap is about the size of the spread between seeds, so there it is close to a tie.
- Better results would probably need new information (the sign of returns, overnight gaps, implied volatility), not a bigger network.

![Test period forecasts](images/vol_test_forecasts.png)

## How the volatility test works

- **Data.** Daily open, high, low and close for `^GSPC` and `^NSEI`, downloaded from Yahoo Finance with `yfinance` when the notebook runs. No data is stored in the repo.
- **Volatility estimate.** I use the daily high-low range (Parkinson, 1980): variance = (ln(High / Low))² / (4 ln 2). It is a noisy proxy for true volatility, because only intraday data would give a precise value.
- **Target.** The log of the average daily variance over the next 5 days.
- **Splits.** Training up to 2017, validation 2018 to 2019, test 2020 onward. The split is by time, never random. The last 5 training rows are left out of training because their targets overlap the validation period.
- **HAR.** A linear regression on the log of the daily, weekly (5-day) and monthly (22-day) average variance (Corsi, 2009).
- **Metrics.** Mean squared error on log variance, and QLIKE on variance (Patton, 2011). QLIKE penalises under-prediction more than over-prediction and still ranks forecasts correctly when the target is a noisy proxy. Forecasts are bias-corrected with half the training residual variance before QLIKE.
- **RNN settings.** I tuned hidden size (4, 8, 16), learning rate (0.01, 0.02, 0.05) and epochs (200, 400, 600) on validation only. All the top settings scored within 0.004 of each other, far inside the noise between seeds. I used 4 hidden units, learning rate 0.05, 600 epochs and gradient clipping at 1.0. The test set was scored once, after choosing.
- **Seeds.** Each RNN result is the mean and standard deviation over 5 random initialisations.

## Checking the RNN

- **Gradient checks.** The backward pass matches numerical gradients to about 1e-9, and matches PyTorch's automatic gradients to about 1e-14 on the same weights and data.
- **Exploding loss.** On a sine-wave prediction task, learning rate 0.1 makes the loss grow by a huge factor every epoch. The loss is a sum over 1,000 steps, so the gradient is large and each step overshoots. Clipping the gradient norm at 5, or using a learning rate of 3e-4, both fix it. See `images/sine_three_runs.png`.
- **Why squared error.** If the errors are Gaussian, maximising the likelihood gives the same answer as minimising the sum of squared errors. The notebook checks this numerically on simulated data.

## Limitations

- The daily range is a noisy volatility estimate, which sets a floor on the error that no model can beat.
- There is one train, validation and test split per market, and only two markets.
- The seed spread measures randomness in training. It does not measure how lucky the test period is. I have not run a significance test (for example Diebold–Mariano).
- Neighbouring days share overlapping 5-day targets, so the test set holds fewer independent samples than its size suggests.
- The RNN settings were tuned on S&P 500 validation data only.
- It has not been tried on intraday data, other horizons or LSTMs.

## Repository layout

```
notebooks/
  01_micrograd_lecture.ipynb
  02_rnn_volatility.ipynb
images/            plots from the notebooks
requirements.txt
LICENSE
```

## Running it

I wrote and ran both notebooks on Google Colab, where everything they need is already installed (the second one installs `yfinance` in its first data cell). Upload a notebook to Colab, or open it from GitHub, and run the cells from top to bottom.

- `01_micrograd_lecture.ipynb` runs in under a minute.
- `02_rnn_volatility.ipynb` takes about 35 minutes in total on Colab. About 20 of those are the tuning cell, and the final test run and the NIFTY run take about 5 minutes each.

To run locally, use `pip install -r requirements.txt`. The first notebook also needs the Graphviz program installed on your system to draw the computation graphs, for example `brew install graphviz` on a Mac. PyTorch is only used for the final gradient check in the second notebook.

## References

- Andrej Karpathy, "The spelled-out intro to neural networks and backpropagation: building micrograd", YouTube, 2022. Code: github.com/karpathy/micrograd.
- Fulvio Corsi, "A Simple Approximate Long-Memory Model of Realized Volatility", Journal of Financial Econometrics 7(2), 174–196, 2009.
- Michael Parkinson, "The Extreme Value Method for Estimating the Variance of the Rate of Return", Journal of Business 53(1), 61–65, 1980.
- Andrew J. Patton, "Volatility forecast comparison using imperfect volatility proxies", Journal of Econometrics 160(1), 246–256, 2011.
- Jeffrey L. Elman, "Finding structure in time", Cognitive Science 14(2), 179–211, 1990.
- Razvan Pascanu, Tomas Mikolov and Yoshua Bengio, "On the difficulty of training recurrent neural networks", ICML, 2013.
- Har Ashish Arora and Dhairya Kuchhal, "A Complete Guide to RNNs, from First Principles to Backpropagation Through Time", June 20, 2025. harashish-arora.github.io/RNNs.pdf
