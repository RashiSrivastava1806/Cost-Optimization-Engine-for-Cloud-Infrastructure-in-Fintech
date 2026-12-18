# PaySim Temporal Distribution Analysis

## 1. Method

The dataset was processed in chunks and aggregated by hourly simulation step.
Daily groups use 24 consecutive steps, with day 1 beginning at step 1.

## 2. Overall temporal coverage

- Hourly steps: 743
- Days represented: 31
- Transactions: 6,362,620
- Fraud cases: 8,213
- Overall fraud prevalence: 0.12908%

## 3. Low-volume hourly steps

| Volume threshold | Steps | Transactions | Fraud cases | Aggregate fraud rate |
|---|---:|---:|---:|---:|
| Fewer than 100 | 341 | 4,839 | 3,832 | 79.18992% |
| Fewer than 500 | 367 | 12,824 | 4,114 | 32.08047% |
| Fewer than 1,000 | 400 | 37,182 | 4,458 | 11.98967% |
| Fewer than 5,000 | 504 | 310,239 | 5,540 | 1.78572% |
| Fewer than 10,000 | 544 | 597,554 | 5,919 | 0.99054% |

## 4. Hourly steps with 100% fraud

- Number of steps: 320
- Transactions in these steps: 3,620
- Fraud cases in these steps: 3,620

A 100% rate in a step with only a handful of transactions is not
equivalent to a large-scale fraud event. Volume must be considered
alongside fraud rate.

## 5. Consecutive low-volume, fraud-heavy intervals

Criteria: fewer than 1,000 transactions per hour and fraud rate of at least 50%.

| Start step | End step | Duration (hours) | Transactions | Fraud cases |
|---:|---:|---:|---:|---:|
| 28 | 32 | 5 | 40 | 40 |
| 50 | 92 | 43 | 522 | 522 |
| 98 | 118 | 21 | 220 | 220 |
| 124 | 128 | 5 | 42 | 42 |
| 148 | 152 | 5 | 72 | 72 |
| 171 | 176 | 6 | 66 | 66 |
| 196 | 200 | 5 | 42 | 42 |
| 218 | 224 | 7 | 64 | 64 |
| 243 | 248 | 6 | 46 | 46 |
| 268 | 272 | 5 | 60 | 60 |
| 292 | 296 | 5 | 62 | 62 |
| 315 | 320 | 6 | 72 | 72 |
| 339 | 344 | 6 | 62 | 62 |
| 363 | 368 | 6 | 64 | 64 |
| 387 | 392 | 6 | 90 | 90 |
| 410 | 412 | 3 | 44 | 44 |
| 414 | 415 | 2 | 32 | 32 |
| 417 | 418 | 2 | 12 | 12 |
| 421 | 421 | 1 | 14 | 14 |
| 424 | 425 | 2 | 42 | 42 |
| 427 | 427 | 1 | 14 | 14 |
| 430 | 430 | 1 | 8 | 8 |
| 432 | 435 | 4 | 22 | 22 |
| 437 | 438 | 2 | 28 | 28 |
| 440 | 441 | 2 | 28 | 28 |
| 443 | 444 | 2 | 30 | 30 |
| 446 | 447 | 2 | 22 | 22 |
| 450 | 450 | 1 | 16 | 16 |
| 456 | 457 | 2 | 28 | 28 |
| 459 | 459 | 1 | 8 | 8 |
| 462 | 465 | 4 | 54 | 54 |
| 467 | 468 | 2 | 24 | 24 |
| 470 | 470 | 1 | 12 | 12 |
| 473 | 473 | 1 | 10 | 10 |
| 475 | 475 | 1 | 14 | 14 |
| 477 | 477 | 1 | 10 | 10 |
| 480 | 482 | 3 | 36 | 36 |
| 484 | 486 | 3 | 26 | 26 |
| 488 | 489 | 2 | 22 | 22 |
| 491 | 491 | 1 | 12 | 12 |
| 494 | 494 | 1 | 8 | 8 |
| 497 | 499 | 3 | 42 | 42 |
| 501 | 501 | 1 | 28 | 28 |
| 504 | 504 | 1 | 10 | 10 |
| 506 | 508 | 3 | 28 | 28 |
| 510 | 513 | 4 | 38 | 38 |
| 515 | 516 | 2 | 20 | 20 |
| 519 | 519 | 1 | 12 | 12 |
| 521 | 521 | 1 | 14 | 14 |
| 523 | 523 | 1 | 30 | 30 |
| 533 | 533 | 1 | 12 | 12 |
| 535 | 537 | 3 | 36 | 36 |
| 539 | 539 | 1 | 4 | 4 |
| 541 | 541 | 1 | 12 | 12 |
| 543 | 543 | 1 | 6 | 6 |
| 553 | 554 | 2 | 26 | 26 |
| 556 | 562 | 7 | 86 | 86 |
| 568 | 568 | 1 | 14 | 14 |
| 572 | 572 | 1 | 18 | 18 |
| 575 | 575 | 1 | 8 | 8 |
| 579 | 579 | 1 | 12 | 12 |
| 581 | 581 | 1 | 10 | 10 |
| 583 | 583 | 1 | 16 | 16 |
| 593 | 593 | 1 | 4 | 4 |
| 600 | 600 | 1 | 18 | 18 |
| 602 | 607 | 6 | 66 | 66 |
| 609 | 609 | 1 | 8 | 8 |
| 611 | 611 | 1 | 14 | 14 |
| 615 | 616 | 2 | 14 | 14 |
| 618 | 618 | 1 | 8 | 8 |
| 620 | 620 | 1 | 8 | 8 |
| 622 | 629 | 8 | 80 | 80 |
| 631 | 636 | 6 | 66 | 66 |
| 638 | 639 | 2 | 28 | 28 |
| 641 | 641 | 1 | 10 | 10 |
| 643 | 643 | 1 | 14 | 14 |
| 645 | 648 | 4 | 54 | 54 |
| 650 | 655 | 6 | 60 | 60 |
| 657 | 658 | 2 | 24 | 24 |
| 660 | 660 | 1 | 12 | 12 |
| 662 | 663 | 2 | 12 | 12 |
| 665 | 666 | 2 | 16 | 16 |
| 668 | 668 | 1 | 8 | 8 |
| 671 | 671 | 1 | 18 | 18 |
| 674 | 674 | 1 | 14 | 14 |
| 676 | 678 | 3 | 22 | 22 |
| 680 | 680 | 1 | 22 | 22 |
| 682 | 682 | 1 | 6 | 6 |
| 685 | 685 | 1 | 14 | 14 |
| 689 | 689 | 1 | 14 | 14 |
| 693 | 693 | 1 | 4 | 4 |
| 696 | 697 | 2 | 18 | 18 |
| 700 | 704 | 5 | 62 | 62 |
| 706 | 706 | 1 | 4 | 4 |
| 708 | 708 | 1 | 4 | 4 |
| 711 | 713 | 3 | 39 | 28 |
| 719 | 743 | 25 | 296 | 296 |

## 6. Interpretation and risks

The hourly distribution is highly irregular. Many low-volume steps
have unusually high fraud prevalence, including long consecutive
runs of steps in which every observed transaction is labelled fraud.

This is consistent with strong temporal structure in the synthetic
data-generation process. It creates a risk that a model could learn
time-period shortcuts rather than transaction-level fraud behaviour.

The distribution also changes substantially over the simulation:
daily transaction volume falls sharply in later periods, while fraud
prevalence rises. This must be considered when constructing validation
and test sets.

## 7. Modelling implications

- Do not use random splitting as the only evaluation strategy.
- Use chronological validation and inspect class counts in every split.
- Do not interpret time-based predictive performance as proof of
  generalizable fraud detection.
- Compare models with and without the simulation step feature.
- Evaluate transaction-level precision and recall, not only aggregate
  hourly fraud rates.
- Keep the final test period untouched during model selection.

## 8. Reproducibility

Run from the repository root:

```bash
python "PaySim Analysis/temporal_analysis.py"
```

The script generates hourly, daily and low-volume interval CSV files
alongside this report.
