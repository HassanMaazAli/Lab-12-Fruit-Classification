

from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

# 1. Load the saved model and accuracy
model_path = os.path.join("model", "model.joblib")

saved_data = joblib.load(model_path)

model = saved_data["model"]
accuracy = saved_data["accuracy"] * 100


# 2. Create the home page
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None
    sweetness = ""
    sourness = ""
    weight = ""

    # 3. Handle form submission
    if request.method == "POST":

        sweetness = request.form.get("sweetness", "")
        sourness = request.form.get("sourness", "")
        weight = request.form.get("weight", "")

        try:
            # Convert inputs into numbers
            sweetness_value = float(sweetness)
            sourness_value = float(sourness)
            weight_value = float(weight)

            # 4. Validate inputs
            if not (0 <= sweetness_value <= 10):
                raise ValueError("Sweetness must be between 0 and 10.")

            if not (0 <= sourness_value <= 10):
                raise ValueError("Sourness must be between 0 and 10.")

            if not (50 <= weight_value <= 300):
                raise ValueError("Weight must be between 50 and 300 grams.")

            # 5. Make fruit prediction
            input_data = [[
                sweetness_value,
                sourness_value,
                weight_value
            ]]

            result = model.predict(input_data)
            prediction = result[0]

        except ValueError as e:
            error = str(e)

        except Exception:
            error = "Please enter valid numeric values."

    # 6. Display results on webpage
    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        sweetness=sweetness,
        sourness=sourness,
        weight=weight,
        accuracy=round(accuracy, 2)
    )


# 7. Run Flask application
if __name__ == "__main__":
    app.run(debug=True)
