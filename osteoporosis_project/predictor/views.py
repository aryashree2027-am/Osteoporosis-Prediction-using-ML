import joblib
import numpy as np
from django.shortcuts import render

model = joblib.load('predictor/model.pkl')

def home(request):
    if request.method == 'POST':
        features = [
            float(request.POST['age']),
            float(request.POST['gender']),
            float(request.POST['hormone']),
            float(request.POST['family_history']),
            float(request.POST['weight']),
            float(request.POST['calcium']),
            float(request.POST['activity']),
            float(request.POST['smoking']),
            float(request.POST['medical']),
            float(request.POST['fracture'])
        ]

        prediction = model.predict([features])

        result = "Osteoporosis" if prediction[0] == 1 else "No Osteoporosis"

        return render(request, 'index.html', {'result': result})

    return render(request, 'index.html')
