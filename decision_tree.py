import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, RocCurveDisplay

def display_cm(test_y, tree_prediction):
    cm_tree = confusion_matrix(test_y, tree_prediction)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_tree, display_labels=['No Malware', 'Malware'])
    disp.plot(cmap = plt.cm.Greens)
    plt.title('LGBM Confusion Matrix')
    plt.show()

def displayAUC(test_y, probabilities):
    fpr, tpr, _ = roc_curve(test_y, probabilities)
    roc_auc = auc(fpr, tpr)
    disp = RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, name=f'auc = {roc_auc:.4f}')
    disp.plot()
    plt.show()

def generate_auc():
    train_chunks = [".\ProcessedData\chunk_2.csv", ".\ProcessedData\chunk_11.csv", ".\ProcessedData\chunk_17.csv", ".\ProcessedData\chunk_6.csv", ".\ProcessedData\chunk_14.csv", ".\ProcessedData\chunk_0.csv", ".\ProcessedData\chunk_13.csv", ".\ProcessedData\chunk_4.csv", ".\ProcessedData\chunk_16.csv", ".\ProcessedData\chunk_10.csv", ".\ProcessedData\chunk_8.csv", ".\ProcessedData\chunk_5.csv", ".\ProcessedData\chunk_3.csv"]
    test_chunks = [".\ProcessedData\chunk_15.csv", ".\ProcessedData\chunk_7.csv", ".\ProcessedData\chunk_9.csv", ".\ProcessedData\chunk_1.csv", ".\ProcessedData\chunk_12.csv"]

    # Load train and test data into dataframes
    train_data = pd.read_csv(train_chunks[0])
    for file_name in train_chunks[1:]:
        train_data = pd.concat([train_data, pd.read_csv(file_name, skiprows=0)])

    test_data = pd.read_csv(test_chunks[0])
    for file_name in test_chunks[1:]:
        test_data = pd.concat([test_data, pd.read_csv(file_name, skiprows=0)])

    train_values = train_data.drop(columns=['MachineIdentifier', 'HasDetections'])
    train_truths = train_data[['HasDetections']]

    test_values = test_data.drop(columns=['MachineIdentifier', 'HasDetections'])
    test_truths = test_data[['HasDetections']]

    classifier = lgb.LGBMClassifier(max_depth=15, num_leaves=500)
    classifier.fit(train_values, train_truths)

    predictions = classifier.predict(test_values)

    #display_cm(test_truths, predictions)

    probabilities = classifier.predict_proba(test_values)[:, 1]

    displayAUC(test_truths, probabilities)

if __name__ == '__main__':
    train_data = pd.read_csv("./train.csv")

    train_values = train_data.drop(columns=['MachineIdentifier', 'HasDetections', 'DefaultBrowsersIdentifier', 'PuaMode', 'Census_ProcessorClass', 'Census_InternalBatteryType', 'Census_IsFlightingInternal', 'Census_ThresholdOptIn', 'Census_IsWIMBootEnabled'])
    train_truths = train_data[['HasDetections']]

    test_data = pd.read_csv("./test.csv")
    test_values = test_data.drop(columns=['MachineIdentifier', 'DefaultBrowsersIdentifier', 'PuaMode', 'Census_ProcessorClass', 'Census_InternalBatteryType', 'Census_IsFlightingInternal', 'Census_ThresholdOptIn', 'Census_IsWIMBootEnabled'])

    machine_id_data = pd.read_csv("./test.csv")
    machine_ids = machine_id_data[['MachineIdentifier']]

    cat_columns = ["ProductName", "EngineVersion", "AppVersion", "AvSigVersion", "Platform", "Processor", "OsVer", "OsPlatformSubRelease", "OsBuildLab", "SkuEdition", "SmartScreen", "Census_MDC2FormFactor", "Census_DeviceFamily", "Census_PrimaryDiskTypeName", "Census_ChassisTypeName", "Census_PowerPlatformRoleName", "Census_OSVersion", "Census_OSArchitecture", "Census_OSBranch", "Census_OSEdition", "Census_OSSkuName", "Census_OSInstallTypeName", "Census_OSWUAutoUpdateOptionsName", "Census_GenuineStateName", "Census_ActivationChannel", "Census_FlightRing"]
    for column in cat_columns:
        if column in train_values:
            train_values[column] = train_values[column].astype('category')
        if column in test_values:
            test_values[column] = test_values[column].astype('category')

    classifier = lgb.LGBMClassifier(max_depth=7, num_leaves=30, learning_rate=.05)
    classifier.fit(train_values, train_truths, categorical_feature=cat_columns)

    predictions = classifier.predict_proba(test_values)[:, 1]

    data = [['MachineIdentifier', 'HasDetections']]

    for i in range(0, len(test_values)):
        data.append([machine_ids.iloc[i, 0], predictions[i]])

    with open('submission.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(data)

    
