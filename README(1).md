# 8 supervised models on a real problem

I compare the 8 classification models that I learned, on the same real data: is a breast tumor **benign** or **malignant**?

![Test accuracy of the 8 models](compare_8_models.png)

## The data

The Breast Cancer Wisconsin dataset, included in scikit-learn:

- 569 tumors: 357 benign, 212 malignant
- 30 measurements for each one (size, shape, texture...)
- Labels: 0 = benign, 1 = malignant

## The models

| Model | Idea |
|---|---|
| Perceptron | corrects the weights when it is wrong |
| Adaline | reduces the distance between the score and the label |
| Logistic regression | gives a probability |
| Linear SVM | takes the widest margin between the classes |
| Kernel SVM | uses the similarity between points, can draw a curve |
| Decision tree | asks yes / no questions |
| Random forest | 100 trees vote |
| KNN | the 5 nearest neighbors vote |

## Method

1. Split: 70 % to learn, 30 % to test, with the same proportion of each class.
2. Standardize the features, with the mean and std of the training set only.
3. Train each model on the same data.
4. Compare the test accuracy and the number of **missed cancers**: malignant tumors that the model calls benign.

## Results

| Model | Train | Test | Missed cancers (out of 64) | Mean test, 5 splits |
|---|---|---|---|---|
| Perceptron | 99.5 % | 93.6 % | 7 | 95.8 % |
| Adaline | 98.0 % | 93.0 % | 11 | 94.2 % |
| **Logistic regression** | 99.7 % | **95.9 %** | **6** | **96.8 %** |
| Linear SVM | 99.7 % | 95.3 % | 6 | 96.1 % |
| Kernel SVM | 99.7 % | 95.3 % | 6 | 96.2 % |
| Decision tree | 100.0 % | 93.0 % | 8 | 91.6 % |
| Random forest | 100.0 % | 93.6 % | 9 | 93.8 % |
| KNN | 98.0 % | 95.9 % | 6 | 95.9 % |

The last column is the mean for `random_state` = 1 to 5 in `train_test_split`.

## What I learned

- **Accuracy is not enough.** Here, a missed cancer is worse than a false alarm.
- **One split is not enough.** The best model changes with the split, so I also look at the mean.
- **A single tree learns by heart:** 100 % on train, but the lowest mean on test.
- **No free lunch:** on this data, a simple logistic regression does better than a random forest.

## Run it

```bash
pip install numpy matplotlib scikit-learn
python compare_8_models.py
```

The results can change a little with another version of scikit-learn.

## Limits

- The models use almost only default settings, without tuning.
- The differences between the best models are small.
- This is a learning project, not a medical tool.

## References

- Sebastian Raschka, Yuxi (Hayden) Liu and Vahid Mirjalili, *Machine Learning with PyTorch and Scikit-Learn*, Packt Publishing, 2022, chapter 3.
- [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository.

## Author

belbekri.mb
