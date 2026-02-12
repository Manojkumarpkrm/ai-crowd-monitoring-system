from flask import Flask, render_template, request, redirect, session, Response, jsonify
import detector
import os

app = Flask(__name__)
app.secret_key = "mall_secret_key"


@app.route("/")
def home():
    if "user" in session:
        return redirect("/dashboard")
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form["username"]
    password = request.form["password"]

    if username == "admin" and password == "admin123":
        session["user"] = username
        return redirect("/dashboard")

    return "Invalid Credentials"


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    return render_template("dashboard.html")


@app.route('/video_feed')
def video_feed():
    return Response(detector.generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/stats")
def stats():
    inside = detector.total_in - detector.total_out
    if inside < 0:
        inside = 0

    return jsonify({
        "inside": inside,
        "total_in": detector.total_in,
        "total_out": detector.total_out
    })


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return redirect("/dashboard")

    file = request.files["video"]
    if file.filename == "":
        return redirect("/dashboard")

    os.makedirs("uploads", exist_ok=True)
    filepath = os.path.join("uploads", file.filename)
    file.save(filepath)

    detector.set_video_source(filepath)

    return redirect("/dashboard")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

