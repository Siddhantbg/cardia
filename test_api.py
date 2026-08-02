#!/usr/bin/env python3
"""
Test script for the Heart Disease Prediction API
"""
import requests
import json

API_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint"""
    print("Testing /health endpoint...")
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}\n")

def test_features():
    """Test the features endpoint"""
    print("Testing /features endpoint...")
    response = requests.get(f"{API_URL}/features")
    print(f"Status: {response.status_code}")
    data = response.json()

def test_prediction():
    """Test the prediction endpoint"""
    print("Testing /predict endpoint...")

    # Dummy data for a patient
    patient_data = {
        "State": 1,
        "Sex": 1,
        "GeneralHealth": 2,
        "PhysicalHealthDays": 10,
        "MentalHealthDays": 0,
        "LastCheckupTime": 1,
        "PhysicalActivities": 1,
        "SleepHours": 7.5,
        "RemovedTeeth": 0,
        "HadAngina": 1,
        "HadStroke": 0,
        "HadAsthma": 0,
        "HadSkinCancer": 0,
        "HadCOPD": 0,
        "HadDepressiveDisorder": 0,
        "HadKidneyDisease": 0,
        "HadArthritis": 0,
        "HadDiabetes": 0,
        "DeafOrHardOfHearing": 0,
        "BlindOrVisionDifficulty": 0,
        "DifficultyConcentrating": 0,
        "DifficultyWalking": 0,
        "DifficultyDressingBathing": 0,
        "DifficultyErrands": 0,
        "SmokerStatus": 0,
        "ECigaretteUsage": 0,
        "ChestScan": 0,
        "RaceEthnicityCategory": 1,
        "AgeCategory": 5,
        "HeightInMeters": 1.75,
        "WeightInKilograms": 75,
        "BMI": 24.5,
        "AlcoholDrinkers": 0,
        "HIVTesting": 0,
        "FluVaxLast12": 1,
        "PneumoVaxEver": 0,
        "TetanusLast10Tdap": 1,
        "HighRiskLastYear": 0,
        "CovidPos": 0
    }
    
    print("\nPatient Data:")
    print(json.dumps(patient_data, indent=2))
    print()
    
    response = requests.post(f"{API_URL}/predict", json=patient_data)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Prediction: {'Disease' if result['prediction'] == 1 else 'No Disease'}")
    print(f"Disease Probability: {result['probability_disease']:.2%}")
    print(f"Risk Level: {result['risk_level']}\n")

if __name__ == "__main__":
    print("=" * 50)
    print("Heart Disease Prediction API Test")
    print("=" * 50 + "\n")
    
    try:
        test_health()
        test_features()
        test_prediction()
        print("All tests passed!")
    except Exception as e:
        print(f"✗ Error: {e}")
