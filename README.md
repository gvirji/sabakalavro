# საჰაერო ხომალდების ფრენის ტრაექტორიებში ანომალიების გამოვლენა (ADS-B + Isolation Forest)

საბაკალავრო პროექტის (ლუკა გვირჯიშვილი, საქართველოს საავიაციო უნივერსიტეტი) პროგრამული პროტოტიპი — Streamlit საიტი.

## ფაილები
| ფაილი | დანიშნულება |
|---|---|
| `app.py` | Streamlit ინტერფეისი |
| `pipeline.py` | მონაცემთა დამუშავება: გაწმენდა → 20-წთ სეგმენტაცია → haversine დინამიკა → ფაზები → Isolation Forest |
| `assets/` | ნაშრომის ნახაზები 1–9 |
| `data/` | აქ ჩააგდე `adsb_hexagon_data.csv` (არასავალდებულო) |

## გაშვება ლოკალურად
```bash
pip install -r requirements.txt
streamlit run app.py
```

## გაშვება Streamlit Community Cloud-ზე
1. ატვირთე ეს საქაღალდე GitHub რეპოზიტორიაში (`app.py` ფესვში უნდა იყოს).
2. გადადი https://share.streamlit.io → **New app** → აირჩიე რეპოზიტორია, branch, Main file path: `app.py`.
3. **Deploy**.

## მონაცემები
საიტი სამ წყაროს მხარს უჭერს: CSV-ის ატვირთვა, `data/adsb_hexagon_data.csv` ან სინთეზური დემო (მხოლოდ ფუნქციონალის სატესტოდ, არა რეალური ADS-B).
საჭირო სვეტები: `timestamp_unix` ან `timestamp`, `icao`, `latitude`, `longitude` (ან `longtitude`), `altitude` (ფუტი).

> გამოვლენილი წერტილები სტატისტიკურად უჩვეულო **კანდიდატებია** და არა დადასტურებული საავიაციო ინციდენტები. სისტემა კვლევითი პროტოტიპია.
