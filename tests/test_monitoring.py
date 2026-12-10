from app.monitoring import calculate_psi
import json
import random
from fastapi.testclient import TestClient
from app.main import app
from unittest.mock import patch

"""
1.import the psi function
2.prepare the reference
3. prepare the incoming data 
4. call the psi function
5.capture results 
6.check the expected
7.Run pytest
"""

# stable distribution
def test_calculate_psi_stable_distrubution():
    with open("artifacts/reference_data.json","r",encoding="utf-8") as file:
        loaded_reference = json.load(file)

    incoming = []

    for _ in range(500):
        labels = ["3-10","11-20","21-30","Above 30"] 
        weights =[1.3407476851554574,26.11247383358804,51.557142306753825,20.989636174502678]
        incoming_promised_days_bin = random.choices(labels,weights=weights,k=1)
        
        if incoming_promised_days_bin[0] == "Above 30":
            incoming_promised_days_bin[0] = "31-200"
            days_range = incoming_promised_days_bin[0].split("-")
        
        days_range = incoming_promised_days_bin[0].split("-")
        promised_days_incoming = random.randint(int(days_range[0]),int(days_range[1]))
        incoming.append(promised_days_incoming)

    current_data = [{"promised_days": value} for value in incoming]

    psi = calculate_psi(loaded_reference,current_data)
    print(psi)

    assert psi < 0.10

# deliberate distrubution shift
def test_calculate_psi_shifted_distribution():
    with open("artifacts/reference_data.json","r",encoding="utf-8") as file:
        loaded_reference = json.load(file)

    incoming = []

    for _ in range(500):
        labels = ["3-10","11-20","21-30","Above 30"] 
        weights =[30,30,25,15]
        incoming_promised_days_bin = random.choices(labels,weights=weights,k=1)
        
        if incoming_promised_days_bin[0] == "Above 30":
            incoming_promised_days_bin[0] = "31-200"
            days_range = incoming_promised_days_bin[0].split("-")
        
        days_range = incoming_promised_days_bin[0].split("-")
        promised_days_incoming = random.randint(int(days_range[0]),int(days_range[1]))
        incoming.append(promised_days_incoming)

    current_data = [{"promised_days": value} for value in incoming]

    psi = calculate_psi(loaded_reference,current_data)
    print(psi)

    assert psi >= 0.25

# mocking 
# stable status
@patch("app.main.calculate_psi", return_value=0.0999)
def test_drift_status_stable(mock_calculate_psi):
    with TestClient(app) as client:
        response = client.get("/monitor/drift")

        assert response.status_code == 200
        assert response.json()["psi"] == 0.0999
        assert response.json()["status"] == "Stable"

        mock_calculate_psi.assert_called_once()


# warning status 
@patch("app.main.calculate_psi", return_value=0.10)
def test_drift_status_warning(mock_calculate_psi):
    with TestClient(app) as client:
        response = client.get("/monitor/drift")

        assert response.status_code == 200
        assert response.json()["psi"] == 0.10
        assert response.json()["status"] == "Warning"

        mock_calculate_psi.assert_called_once()

# alarm status 
@patch("app.main.calculate_psi", return_value=0.25)
def test_drift_status_alarm(mock_calculate_psi):
    with TestClient(app) as client:
        response = client.get("/monitor/drift")

        assert response.status_code == 200
        assert response.json()["psi"] == 0.25
        assert response.json()["status"] == "Alarm"

        mock_calculate_psi.assert_called_once()