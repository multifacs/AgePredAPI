# AgePredAPI

Age prediction API using cognitive test features, with models available in both scikit-learn and ONNX formats.

## Models

### Bagging Age Predictor (`Bagging_age_predictor`)

- **Original:** `Bagging_age_predictor.joblib` — sklearn `Pipeline` (ColumnTransformer → SimpleImputer → RobustScaler → BaggingRegressor)
- **ONNX:** `Bagging_age_predictor.onnx`
- **Inputs (3):**
  - `swallow_time_red` (float32, shape `[N, 1]`)
  - `munster_mean_attempt_time` (float32, shape `[N, 1]`)
  - `stroop_var_attempt_time` (float32, shape `[N, 1]`)
- **Output:** `variable` (float32, shape `[N, 1]`) — predicted age

### SVR Age Predictor (`age_model_svr`)

- **Original:** `age_model_svr.pkl` — sklearn `ExtraTreesRegressor`
- **ONNX:** `age_model_svr.onnx`
- **Input:** `X` (float32, shape `[N, 12]`) — columns: `cam_aver_time`, `cam_aver_abs_delta`, `math_aver_time`, `math_part_correct`, `mem_aver_time`, `mem_part_correct`, `mun_aver_time`, `str_aver_time`, `str_part_correct`, `swa_aver_time`, `swa_part_correct`, `sex`
- **Output:** `variable` (float32, shape `[N, 1]`) — predicted age

## ONNX Conversion

Conversion was done with `skl2onnx`. The original models were trained with scikit-learn 1.6.1; loading them on newer versions requires a monkey-patch for the removed `_RemainderColsList` class (handled in `convert_to_onnx.py`). The ONNX files themselves have no such dependency.

To re-generate the ONNX files:

```bash
pip install scikit-learn==1.6.1 joblib skl2onnx onnx onnxruntime
python convert_to_onnx.py
```

> Using sklearn 1.6.1 avoids the version-mismatch patch entirely. If you use a newer sklearn, the script applies the patch automatically.

## Usage

### Python / FastAPI (original sklearn models)

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

POST to `/predict` with JSON body:

```json
{
  "swallow_time_red": 3.5,
  "munster_mean_attempt_time": 2.8,
  "stroop_var_attempt_time": 1.2
}
```

### JavaScript / onnxruntime-web

```js
import { InferenceSession, Tensor } from "onnxruntime-web";

// --- Bagging model ---
const baggingSession = await InferenceSession.create("Bagging_age_predictor.onnx");

const result = await baggingSession.run({
  swallow_time_red: new Tensor("float32", [3.5], [1, 1]),
  munster_mean_attempt_time: new Tensor("float32", [2.8], [1, 1]),
  stroop_var_attempt_time: new Tensor("float32", [1.2], [1, 1]),
});
console.log("Predicted age:", result.variable.data[0]);

// --- SVR model ---
const svrSession = await InferenceSession.create("age_model_svr.onnx");

const features = new Tensor(
  "float32",
  [0.5, 0.3, 1.2, 0.8, 2.1, 0.6, 1.4, 0.9, 0.7, 1.1, 0.4, 1.0],
  [1, 12]
);

const svrResult = await svrSession.run({ X: features });
console.log("Predicted age:", svrResult.variable.data[0]);
```

**Notes for browser usage:**

- Place `.onnx` files in a publicly accessible directory (e.g., `public/`)
- The WASM files from `onnxruntime-web/dist/` must also be served alongside
- Input/output names and tensor types must match the model bindings exactly
