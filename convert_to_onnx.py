import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import sklearn.compose._column_transformer


class _RemainderColsList:
    def __init__(self, *args, **kwargs):
        pass


sklearn.compose._column_transformer._RemainderColsList = _RemainderColsList

import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

bagging_model = joblib.load("Bagging_age_predictor.joblib")
svr_model = joblib.load("age_model_svr.pkl")

onx_bagging = convert_sklearn(
    bagging_model,
    initial_types=[
        ("swallow_time_red", FloatTensorType([None, 1])),
        ("munster_mean_attempt_time", FloatTensorType([None, 1])),
        ("stroop_var_attempt_time", FloatTensorType([None, 1])),
    ],
    target_opset=19,
)
with open("Bagging_age_predictor.onnx", "wb") as f:
    f.write(onx_bagging.SerializeToString())
print("Saved Bagging_age_predictor.onnx")

onx_svr = convert_sklearn(
    svr_model,
    initial_types=[("X", FloatTensorType([None, 12]))],
    target_opset=19,
)
with open("age_model_svr.onnx", "wb") as f:
    f.write(onx_svr.SerializeToString())
print("Saved age_model_svr.onnx")

import onnxruntime as ort

print("\n--- Verifying Bagging model ---")
sess_b = ort.InferenceSession("Bagging_age_predictor.onnx")
inp_b = sess_b.get_inputs()
out_b = sess_b.get_outputs()
print(f"Inputs:  {[(i.name, i.shape, i.type) for i in inp_b]}")
print(f"Outputs: {[(o.name, o.shape, o.type) for o in out_b]}")
test_input_b = {
    "swallow_time_red": np.array([[3.5]], dtype=np.float32),
    "munster_mean_attempt_time": np.array([[2.8]], dtype=np.float32),
    "stroop_var_attempt_time": np.array([[1.2]], dtype=np.float32),
}
pred_onnx_b = sess_b.run(None, test_input_b)
print(f"ONNX prediction: {pred_onnx_b[0].ravel()}")

print("\n--- Verifying SVR model ---")
sess_s = ort.InferenceSession("age_model_svr.onnx")
inp_s = sess_s.get_inputs()
out_s = sess_s.get_outputs()
print(f"Inputs:  {[(i.name, i.shape, i.type) for i in inp_s]}")
print(f"Outputs: {[(o.name, o.shape, o.type) for o in out_s]}")
test_s = np.random.randn(1, 12).astype(np.float32)
pred_onnx_s = sess_s.run(None, {inp_s[0].name: test_s})
print(f"ONNX prediction: {pred_onnx_s[0].ravel()}")
