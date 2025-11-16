from datasets import load_or_create_dataset
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

all_obs, all_targets = load_or_create_dataset()
X = all_obs.reshape(all_obs.shape[0], -1)  # -1自动计算4×8=32
y = all_targets.reshape((-1 ,1))
print("Dataset shape:")
print(f"Observations shape: {X.shape}")
print(f"Targets shape: {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train shape: {X_train.shape}")
print(f"Test shape: {X_test.shape}")

model = RandomForestClassifier(n_estimators=20,random_state=42)
model.fit(X_train, y_train)

print(f"Train R^2: {model.score(X_train, y_train)}")
print(f"Test R^2: {model.score(X_test, y_test)}")

# 模型持久化
import pickle

# 保存模型
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
