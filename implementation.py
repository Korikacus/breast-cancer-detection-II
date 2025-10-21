import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from time import time

def random_forest_train():
	# 導入數據集
	dataset = pd.read_csv('Breast Cancer Data.csv')
	X = dataset.iloc[:, 2:32].values
	y = dataset.iloc[:, 1].values

	# 編碼類別數據
	labelencoder = LabelEncoder()
	y = labelencoder.fit_transform(y)
	
	# 打印數據集信息
	print("數據集信息：")
	print(f"總樣本數：{len(y)}")
	print(f"良性樣本數：{np.sum(y == 0)}")
	print(f"惡性樣本數：{np.sum(y == 1)}")
	print(f"良性樣本比例：{np.sum(y == 0)/len(y):.2%}")
	print(f"惡性樣本比例：{np.sum(y == 1)/len(y):.2%}")

	# 分割訓練集和測試集
	global X_test, y_test
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

	# 特徵縮放
	global sc
	sc = StandardScaler()
	X_train = sc.fit_transform(X_train)
	X_test = sc.transform(X_test)

	# 使用SMOTE處理類別不平衡
	smote = SMOTE(random_state=42)
	X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
	
	print("\n平衡後的訓練集信息：")
	print(f"總樣本數：{len(y_train_balanced)}")
	print(f"良性樣本數：{np.sum(y_train_balanced == 0)}")
	print(f"惡性樣本數：{np.sum(y_train_balanced == 1)}")

	# 定義參數網格
	param_grid = {
		'n_estimators': [100, 200, 300],
		'max_depth': [10, 20, 30, None],
		'min_samples_split': [2, 5, 10],
		'min_samples_leaf': [1, 2, 4],
		'class_weight': ['balanced', 'balanced_subsample']
	}

	# 創建基礎模型
	base_model = RandomForestClassifier(random_state=42)

	# 使用網格搜索找到最佳參數
	print("\n開始網格搜索最佳參數...")
	grid_search = GridSearchCV(
		estimator=base_model,
		param_grid=param_grid,
		cv=5,
		scoring='f1',
		n_jobs=-1,
		verbose=1
	)
	
	grid_search.fit(X_train_balanced, y_train_balanced)
	
	print("\n最佳參數：")
	print(grid_search.best_params_)
	
	# 使用最佳參數創建模型
	clf = RandomForestClassifier(**grid_search.best_params_, random_state=42)
	clf.fit(X_train_balanced, y_train_balanced)
	
	# 進行交叉驗證
	cv_scores = cross_val_score(clf, X_train_balanced, y_train_balanced, cv=5, scoring='f1')
	print(f"\n交叉驗證 F1 分數：{cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
	
	# 在測試集上評估模型
	y_pred = clf.predict(X_test)
	print("\n測試集評估結果：")
	print(classification_report(y_test, y_pred))
	
	# 打印混淆矩陣
	cm = confusion_matrix(y_test, y_pred)
	print("\n混淆矩陣：")
	print(cm)
	
	# 計算並打印各類別的準確率
	benign_accuracy = cm[0,0] / (cm[0,0] + cm[0,1])
	malignant_accuracy = cm[1,1] / (cm[1,0] + cm[1,1])
	print(f"\n良性樣本準確率：{benign_accuracy:.3f}")
	print(f"惡性樣本準確率：{malignant_accuracy:.3f}")
	
	return clf

def random_forest_predict(clf, inp):
	t = time()
	# 確保輸入數據的形狀正確
	if len(inp.shape) == 1:
		inp = inp.reshape(1, -1)
	
	# 特徵縮放
	inp = sc.transform(inp)
	
	# 獲取預測結果和概率
	output = clf.predict(inp)
	probabilities = clf.predict_proba(inp)
	
	# 打印預測信息
	print("\n預測信息：")
	print(f"預測類別：{'惡性' if output[0] == 1 else '良性'}")
	print(f"良性概率：{probabilities[0][0]:.3f}")
	print(f"惡性概率：{probabilities[0][1]:.3f}")
	print(f"預測時間：{time()-t:.3f}秒")
	
	return output, probabilities, time()-t