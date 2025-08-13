from flask import Flask,render_template,request
import numpy as np
import tensorflow
import keras
from keras.models import load_model

app = Flask(__name__)

model = load_model('titanic_model.h5')

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':

        age = float(request.form['age'])
        sex = float(request.form['sex'])
        SibSp = int(request.form['sibsp'])
        Parch = int(request.form['parch'])

        Embarked = int(request.form['embarked'])
        Pclass = int(request.form['pclass'])
        Fare = float(request.form['fare'])

        input_data = np.array([[age, sex, SibSp, Parch,Embarked,Pclass,Fare]])

        prediction = model.predict(input_data)
        survived = 1 if prediction[0][0] >= 0.5 else 0

        return render_template('result.html', survived=survived)
    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)



