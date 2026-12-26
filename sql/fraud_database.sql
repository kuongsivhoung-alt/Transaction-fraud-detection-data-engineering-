-- MySQL schema. Safe to run again: existing tables and rows are kept.
CREATE DATABASE IF NOT EXISTS FraudDetectionDB;
USE FraudDetectionDB;

-- Historical data, loaded by src/data_processing/load_data.py
CREATE TABLE IF NOT EXISTS historical_transactions (
    step INT,
    `type` VARCHAR(20),
    amount DECIMAL(18, 2),
    nameOrig VARCHAR(50),
    oldbalanceOrg DECIMAL(18, 2),
    newbalanceOrig DECIMAL(18, 2),
    nameDest VARCHAR(50),
    oldbalanceDest DECIMAL(18, 2),
    newbalanceDest DECIMAL(18, 2),
    isFraud INT,
    isFlaggedFraud INT,
    transaction_timestamp VARCHAR(50)
);

-- Incoming transactions, written by src/streaming/simulate.py
CREATE TABLE IF NOT EXISTS live_transactions (
    id INT AUTO_INCREMENT PRIMARY KEY, -- arrival order; lets inference find unscored rows
    step INT,
    `type` VARCHAR(20),
    amount DECIMAL(18, 2),
    nameOrig VARCHAR(50),
    oldbalanceOrg DECIMAL(18, 2),
    newbalanceOrig DECIMAL(18, 2),
    nameDest VARCHAR(50),
    oldbalanceDest DECIMAL(18, 2),
    newbalanceDest DECIMAL(18, 2),
    isFraud INT,
    isFlaggedFraud INT,
    transaction_timestamp VARCHAR(50)
);

-- Model results, written by src/inference/predict.py
CREATE TABLE IF NOT EXISTS fraud_predictions (
    transaction_id INT PRIMARY KEY, -- live_transactions.id; each transaction is scored once
    step INT,
    `type` VARCHAR(20),
    amount DOUBLE,
    nameOrig VARCHAR(50),
    oldbalanceOrg DOUBLE,
    newbalanceOrig DOUBLE,
    nameDest VARCHAR(50),
    oldbalanceDest DOUBLE,
    newbalanceDest DOUBLE,
    prediction DOUBLE,
    `timestamp` DATETIME
);
