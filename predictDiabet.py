import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# 1. Veri Yükleme
data = pd.read_csv("sklearn/diabetes.csv")

# 2. Keşifçi Veri Analizi (KVA)
# Bu adım modelin skorunu etkilemez, ancak veriyi anlamak açısından faydalıdır.
data_group = data.groupby("Outcome").mean()

# CSV dosyamızı kullanarak model için giriş verilerini oluşturuyoruz.
# X: bağımsız değişkenler (cevap hariç tüm veriler)
X = data.drop(columns="Outcome", axis=1)

# y: bağımlı değişken (tahmin edilmek istenen değer)
y = data["Outcome"]

# Verimizi %80 eğitim, %20 test olarak ayırıyoruz.
XTrain, XTest, yTrain, yTest = train_test_split(X, y, train_size=0.8, random_state=0)

# Aşırı büyük veya küçük değerler öğrenmeyi bozmasın diye verileri ölçeklendiriyoruz.
scale = StandardScaler()
XTrainScaled = scale.fit_transform(XTrain)
XTestScaled = scale.transform(XTest)

# Kullanılacak modellerin tanımlanması
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Gaussian NB": GaussianNB()
}

# Modelleri eğitip başarı oranlarını otomatik olarak yazdırıyoruz.
for name, model in models.items():
    model.fit(XTrainScaled, yTrain)
    y_prediction = model.predict(XTestScaled)
    acc_score = accuracy_score(yTest, y_prediction)
    recall_score_value = recall_score(yTest, y_prediction)
    precision_score_value = precision_score(yTest, y_prediction)

    print(f"Model: {name}")
    print(f"  Accuracy Score  : {acc_score:.4f}")
    print(f"  Recall Score    : {recall_score_value:.4f}")
    print(f"  Precision Score : {precision_score_value:.4f}")
    print("-" * 40)

