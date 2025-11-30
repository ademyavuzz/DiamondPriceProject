import pickle
import pandas as pd

def main():
    #load modal
    with open("svm_model.pkl", "rb") as f: #rb : read binary
        saved_data = pickle.load(f)

    model = saved_data["model"]
    x_test_scaled  = pd.read_csv("test.csv")
    print(model.predict(x_test_scaled))


if __name__ == "__main__":
    main()








