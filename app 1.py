from flask import Flask, jsonify, request
import os
import csv
from statistics import mean
import pickle
import flask

app = Flask(__name__)
CSV_FILENAME = "movie_success_rate 1.csv"


# Simple request logger to help diagnose external client 404s
@app.before_request
def log_request():
	try:
		data = request.get_data(as_text=True)
	except Exception:
		data = '<unreadable body>'
	print(f"[REQUEST] {request.method} {request.path} BODY={data}")
	# continue handling
	return None


def load_data():
	base = os.path.dirname(os.path.abspath(__file__))
	path = os.path.join(base, CSV_FILENAME)
	rows = []
	if not os.path.exists(path):
		return rows
	with open(path, newline='', encoding='utf-8') as f:
		reader = csv.DictReader(f)
		for r in reader:
			item = {}
			for k, v in r.items():
				if v is None:
					item[k] = None
					continue
				v = v.strip()
				if v == '':
					item[k] = None
					continue
				try:
					if '.' in v:
						item[k] = float(v)
					else:
						item[k] = int(v)
				except Exception:
					item[k] = v
			rows.append(item)
	return rows


DB = load_data()

# Load ML model if available
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
model = None
try:
	if os.path.exists(MODEL_PATH):
		with open(MODEL_PATH, "rb") as mf:
			model = pickle.load(mf)
except Exception:
	model = None


@app.route('/')
def index():
	return jsonify({
		"app": "Mock API",
		"endpoints": ["/movies", "/movies/<id>", "/stats"]
	})


@app.route('/routes')
def list_routes():
	routes = [str(r) for r in app.url_map.iter_rules()]
	return jsonify({"routes": routes})


@app.route('/movies')
def list_movies():
	limit = request.args.get('limit', type=int)
	min_success = request.args.get('min_success', type=float)
	results = DB
	if min_success is not None:
		candidates = ["success_rate", "success", "success%", "success_pct"]
		col = next((c for c in candidates if any(c in r for r in DB)), None)
		if col:
			results = [r for r in results if (r.get(col) is not None and float(r.get(col)) >= min_success)]
		else:
			results = []
	if limit is not None:
		results = results[:limit]
	return jsonify(results)


@app.route('/movies/<int:idx>')
def get_movie(idx):
	if idx < 0 or idx >= len(DB):
		return jsonify({"error": "not found"}), 404
	return jsonify(DB[idx])


@app.route('/stats')
def stats():
	if not DB:
		return jsonify({})
	candidates = ["success_rate", "success", "success%", "success_pct"]
	col = next((c for c in candidates if any(isinstance(r.get(c), (int, float)) for r in DB)), None)
	if col:
		vals = [r.get(col) for r in DB if isinstance(r.get(col), (int, float))]
		return jsonify({"count": len(DB), "mean_success_rate": mean(vals)})
	numeric = {}
	for k in DB[0].keys():
		colvals = [r.get(k) for r in DB if isinstance(r.get(k), (int, float))]
		if colvals:
			numeric[k] = mean(colvals)
	return jsonify({"count": len(DB), "numeric_means": numeric})


@app.route('/predict', methods=['POST'])
def predict():
	if model is None:
		return jsonify({"error": "model not loaded"}), 503
	payload = request.get_json(silent=True)
	if not payload:
		return jsonify({"error": "invalid json"}), 400
	data = payload.get("features") or payload.get("data")
	if data is None:
		return jsonify({"error": "No features provided"}), 400
	try:
		prediction = model.predict([data])
		pred = prediction[0]
		try:
			pred = int(pred)
		except Exception:
			try:
				pred = float(pred)
			except Exception:
				pass
		return jsonify({"prediction": pred})
	except Exception as e:
		return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
	app.run(host='0.0.0.0', port=5000, debug=True)


