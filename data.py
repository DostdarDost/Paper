"""Download and preprocess the three public used-car data sets used in the paper."""
import os
import urllib.request
import numpy as np
import pandas as pd

URLS = {
    "D1": ("cardekho301.csv", "https://raw.githubusercontent.com/krishnaik06/Car-Price-Prediction/master/car%20data.csv"),
    "D2": ("cardekho15k.csv", "https://raw.githubusercontent.com/manishkr1754/CarDekho_Used_Car_Price_Prediction/main/notebooks/data/cardekho_dataset.csv"),
    "D3": ("craigslist_vehicles.csv", "https://media.githubusercontent.com/media/jbeno/usedcar/main/data/vehicles.csv"),
}
def fetch(key, data_dir="data"):
    fname, url = URLS[key]
    path = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        print("downloading", key, "...")
        urllib.request.urlretrieve(url, path)
    return pd.read_csv(path)

def prep_D1(df):
    df = df.copy()
    ref_year = df["Year"].max() + 1
    age = (ref_year - df["Year"]).astype(float)
    km = df["Kms_Driven"].astype(float)
    pp = df["Present_Price"].astype(float)
    price = df["Selling_Price"].astype(float)  # lakh INR
    num_lin = pd.DataFrame({"age": age, "age2": age**2, "log_km": np.log1p(km),
                            "log_present_price": np.log(pp), "owner": df["Owner"].astype(float)})
    cat = pd.DataFrame({"car_name": df["Car_Name"].str.lower().str.strip(), "fuel": df["Fuel_Type"],
                        "seller": df["Seller_Type"], "transmission": df["Transmission"]})
    tree = pd.DataFrame({"age": age, "km": km, "present_price": pp, "owner": df["Owner"].astype(float)})
    paper_num = pd.DataFrame({"age": age, "km": km, "present_price": pp, "owner": df["Owner"].astype(float)})
    paper_cat = cat[["fuel", "seller", "transmission"]]
    return dict(price=price.values, num_lin=num_lin, cat=cat, tree_num=tree, paper_num=paper_num,
                paper_cat=paper_cat, age_col="age", km_col="log_km", unit="lakh INR")

def prep_D2(df):
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")]).copy()
    df = df[(df.selling_price > 0) & (df.km_driven > 0) & (df.km_driven <= 1_000_000)]
    df = df[(df.engine > 0) & (df.max_power > 0) & (df.mileage > 0)].drop_duplicates()
    age = df["vehicle_age"].astype(float)
    km = df["km_driven"].astype(float)
    price = df["selling_price"].astype(float) / 1e5     # lakh INR (same unit as D1)
    num_lin = pd.DataFrame({"age": age, "age2": age**2, "log_km": np.log1p(km),
                            "log_engine": np.log(df.engine), "log_power": np.log(df.max_power),
                            "mileage": df.mileage.astype(float), "seats": df.seats.astype(float)})
    cat = pd.DataFrame({"brand": df.brand.str.lower(), "model": (df.brand + " " + df.model).str.lower(),
                        "seller": df.seller_type, "fuel": df.fuel_type, "transmission": df.transmission_type})
    tree = pd.DataFrame({"age": age, "km": km, "engine": df.engine.astype(float),
                         "power": df.max_power.astype(float), "mileage": df.mileage.astype(float),
                         "seats": df.seats.astype(float)})
    paper_num = tree.copy()
    paper_cat = cat[["seller", "fuel", "transmission"]]
    out = dict(price=price.values, num_lin=num_lin, cat=cat, tree_num=tree, paper_num=paper_num,
               paper_cat=paper_cat, age_col="age", km_col="log_km", unit="lakh INR")
    return {k: (v.reset_index(drop=True) if isinstance(v, pd.DataFrame) else v) for k, v in out.items()}

def prep_D3(df):
    df = df.copy()
    df = df[(df.price >= 500) & (df.price <= 150_000)]
    df = df[(df.year >= 1990) & (df.year <= 2021)]
    df = df[(df.odometer > 0) & (df.odometer <= 500_000)]
    df = df.dropna(subset=["manufacturer", "model", "fuel", "transmission"])
    feat = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer",
            "title_status", "transmission", "drive", "size", "type", "paint_color", "state"]
    df = df[feat].drop_duplicates()
    age = (2022 - df["year"]).astype(float)
    km = df["odometer"].astype(float) * 1.609344   # miles -> km for uniform reporting
    price = df["price"].astype(float) / 1000.0     # thousand USD
    model1 = df["model"].astype(str).str.lower().str.strip().str.split().str[:1].str.join(" ")
    num_lin = pd.DataFrame({"age": age, "age2": age**2, "log_km": np.log1p(km)})
    cats = ["manufacturer", "condition", "cylinders", "fuel", "title_status", "transmission",
            "drive", "size", "type", "paint_color", "state"]
    cat = df[cats].fillna("missing").astype(str)
    cat.insert(1, "model", df["manufacturer"].astype(str) + " " + model1)
    tree = pd.DataFrame({"age": age, "km": km})
    paper_num = tree.copy()
    paper_cat = cat[["fuel", "transmission", "condition", "title_status"]]
    out = dict(price=price.values, num_lin=num_lin, cat=cat, tree_num=tree, paper_num=paper_num,
               paper_cat=paper_cat, age_col="age", km_col="log_km", unit="thousand USD")
    return {k: (v.reset_index(drop=True) if isinstance(v, pd.DataFrame) else v) for k, v in out.items()}


NAMES = {"D1": "CarDekho-301", "D2": "CarDekho-15k", "D3": "Craigslist-US"}
PREP = {"D1": prep_D1, "D2": prep_D2, "D3": prep_D3}


def load(key, data_dir="data"):
    """Return the preprocessed data set `key` in {"D1", "D2", "D3"}."""
    os.makedirs(data_dir, exist_ok=True)
    return PREP[key](fetch(key, data_dir))
