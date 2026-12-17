# Prepara los datos agregados que usa index.html
# Misma limpieza que el notebook hotel_bookings.R de la asignatura
# Uso: python preparar_datos.py  (con hotel_bookings.csv en la misma carpeta)

import json
import numpy as np
import pandas as pd

x = pd.read_csv("hotel_bookings.csv")

# limpieza igual que en el notebook
x = x[x.adults < 5]
x["children"] = x["children"].fillna(0)
x = x[(x.children < 5) & (x.babies < 5)]
x = x[(x.adr > 0) & (x.adr < 1000)]
noches = x.stays_in_week_nights + x.stays_in_weekend_nights
personas = x.adults + x.children + x.babies
x = x[(noches > 0) & (personas > 0)].copy()

# fecha de llegada y fecha del ultimo estado
meses = ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"]
x["mes"] = x.arrival_date_month.map({m: i + 1 for i, m in enumerate(meses)})
x["dia"] = pd.to_datetime(dict(year=x.arrival_date_year, month=x.mes, day=x.arrival_date_day_of_month))
x["rsd"] = pd.to_datetime(x.reservation_status_date)
x["nr"] = x.deposit_type == "Non Refund"
nd = x[~x.nr]

out = {"n_total": len(x), "tasa_total": round(x.is_canceled.mean(), 4)}

# 1. cancelacion por hotel
out["hoteles"] = []
for h, nombre in [("City Hotel", "Hotel urbano (Lisboa)"), ("Resort Hotel", "Resort (Algarve)")]:
    d = x[x.hotel == h]
    out["hoteles"].append({"hotel": nombre, "n": len(d), "canceladas": int(d.is_canceled.sum()),
                           "tasa": round(d.is_canceled.mean(), 4)})

# 2. cancelacion por tipo de deposito
out["deposito"] = []
for dep, nombre in [("No Deposit", "Sin depósito"), ("Refundable", "Depósito reembolsable"),
                    ("Non Refund", "No reembolsable")]:
    d = x[x.deposit_type == dep]
    out["deposito"].append({"tipo": nombre, "n": len(d), "tasa": round(d.is_canceled.mean(), 4)})

# 3. cancelaciones por dia, separando las no reembolsables
canc = x[x.reservation_status == "Canceled"].copy()
canc["dias_antes"] = (canc.dia - canc.rsd).dt.days
serie = canc.groupby([canc.rsd.dt.strftime("%Y-%m-%d"), "nr"]).size().unstack(fill_value=0)
out["serie_dias"] = serie.index.tolist()
out["serie_nr"] = serie[True].astype(int).tolist()
out["serie_resto"] = serie[False].astype(int).tolist()
out["sin_nr"] = {"n": len(nd), "tasa": round(nd.is_canceled.mean(), 4)}

# 4. cancelacion segun la antelacion, hasta 365 dias
cortes = [-1, 7, 30, 60, 90, 120, 150, 180, 240, 300, 365]
tramos = ["0-7", "8-30", "31-60", "61-90", "91-120", "121-150", "151-180", "181-240", "241-300", "301-365"]
out["lead_labels"] = tramos
out["lead_mid"] = [3.5, 19, 45.5, 75.5, 105.5, 135.5, 165.5, 210.5, 270.5, 333]
out["lead"] = {}
for clave, hotel in [("ambos", None), ("city", "City Hotel"), ("resort", "Resort Hotel")]:
    out["lead"][clave] = {}
    for grupo, d in [("todas", x), ("sin_nr", nd)]:
        if hotel:
            d = d[d.hotel == hotel]
        d = d[d.lead_time <= 365]
        g = d.groupby(pd.cut(d.lead_time, bins=cortes, labels=tramos), observed=False).is_canceled.agg(["mean", "size"])
        out["lead"][clave][grupo] = {"tasa": g["mean"].round(4).tolist(), "n": g["size"].astype(int).tolist()}

# 5. cuantos dias antes de llegar se cancela (sin no reembolsables)
canc_nd = canc[~canc.nr]
out["timing"] = {}
for clave, hotel in [("ambos", None), ("city", "City Hotel"), ("resort", "Resort Hotel")]:
    d = canc_nd if hotel is None else canc_nd[canc_nd.hotel == hotel]
    hist = np.bincount(np.clip(d.dias_antes.values, 0, 365), minlength=366)
    acum = np.cumsum(hist) / len(d)
    out["timing"][clave] = {"n": len(d), "mediana": float(d.dias_antes.median()),
                            "hist": hist.tolist(), "acum": np.round(acum, 4).tolist()}

with open("datos_historia.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"), default=int)

print("reservas:", out["n_total"], "| cancelacion:", out["tasa_total"], "| sin no reembolsables:", out["sin_nr"]["tasa"])
