from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("Iris.csv")
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.info)
print(df.describe())
print("MISSING")
print("Before")
print(df.isnull().sum())
df['SepalLengthCm']=df['SepalLengthCm'].fillna(df['SepalLengthCm'].mean())
df['SepalWidthCm']=df['SepalWidthCm'].fillna(df['SepalWidthCm'].mean())
df['PetalLengthCm']=df['PetalLengthCm'].fillna(df['PetalWidthCm'].mean())
df['PetalWidthCm']=df['PetalWidthCm'].fillna(df['PetalWidthCm'].mean())
df['Species']=df['Species'].fillna(df['Species'].mode()[0])
print("After")
print(df.isnull().sum())
print("DUPLICATES")
print("Before")
print(df.duplicated().sum())
print(df[df.duplicated()])
df.drop_duplicates(inplace=True)
print("After")
print(df.duplicated().sum())
print("REMOVE COLUMNS")
print(df.columns)
df.drop('Id',axis=1,inplace=True)
print("display")
print(df.head())

print("feature encoding")
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])
print(df)

print("feature scaling")
scaler = MinMaxScaler()
df[["SepalLengthCm", "SepalWidthCm","PetalLengthCm", "PetalWidthCm"]] = scaler.fit_transform(df[["SepalLengthCm", "SepalWidthCm","PetalLengthCm", "PetalWidthCm"]])
print(df)

print("feature creation")
df['SepalArea'] = df['SepalLengthCm']*df['SepalWidthCm']
df['PetalArea'] = df['PetalLengthCm']*df['PetalWidthCm']
print(df)

df.to_csv("iris_new.csv",index=False)
print("Saved")

#EDA

#Histogram
plt.hist(df['SepalLengthCm'],bins=10)
plt.xlabel('Sepal Length')
plt.ylabel('Frequency')
plt.title('Distribution of Sepal Length')
plt.show()

# Bargraph
counts = df['Species'].value_counts()
plt.bar(counts.index, counts.values)
plt.xlabel('Species')
plt.ylabel('Count')
plt.title("Number of flowers")
plt.show()

#pie chart
counts=df['Species'].value_counts()
plt.pie(counts.values, labels=counts.index,autopct='%1.1f%%')
plt.title("Percentage of each species")
plt.show()

#box graph
plt.boxplot(df['SepalLengthCm'])
plt.title("Box Plot of Sepal Length")
plt.ylabel("Sepal Length")
plt.show()

#scatter graph
plt.scatter(df['SepalLengthCm'], df['PetalLengthCm'])
plt.title("Scatter Plot of Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.show()

#heat map
corr = df.select_dtypes(include='number').corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heat Map")
plt.show()

#confusion matrix
X = df.drop(columns=['Species', 'Id'], errors='ignore')
y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
display = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=model.classes_)
display.plot(cmap='Purples')
plt.title("Confusion Matrix")
plt.show()

#decision tree
X = df.drop(columns=['Species', 'Id'], errors='ignore')
y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred)
dt_accuracy = accuracy_score(y_test, y_pred)
print("Decision Tree Accuracy:", dt_accuracy)

#Random forest
X = df.drop(columns=['Species', 'Id'], errors='ignore')
y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred)
rf_pred = model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)
print("Random Forest Accuracy:", rf_accuracy)

#visualization
models = ['Decision Tree', 'Random Forest']
accuracies = [dt_accuracy, rf_accuracy]
plt.bar(models, accuracies)
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison")
plt.ylim(0, 1)
plt.show()

