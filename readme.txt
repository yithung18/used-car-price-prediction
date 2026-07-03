
Open Powershell terminal 
> python -m venv venv 
> .\venv\Scripts\Activate.ps1
"deactivate" to stop the virtual environment

one time only 
> python -m pip install -r requirements.txt

one time only
Ensure the trained model exists
Confirm trained_model.joblib is present.
If missing, run:
> python export_model.py 
Three machine learning algorithms 
* random forest
* extreme gradient boosting
* gradient boosting 

Run the Flask app
> python app.py

The web app binds to port 5000 by default.
Open the site
In your browser go to: http://127.0.0.1:5000/ (or http://localhost:5000/)

