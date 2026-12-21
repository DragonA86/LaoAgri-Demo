# LaoAgri Demo 🌱

**ສຳຫຼວດ Arabica ແລະ Robusta ດ້ວຍຂໍ້ມູນຈຳລອງ**

ລອງປ່ຽນອຸນຫະພູມຈາກ 19 ເປັນ 25°C ໃນໜ້າທົດລອງປັບຄ່າ ແລ້ວສັງເກດວ່າຄະແນນກາເຟສອງຊະນິດປ່ຽນແນວໃດ. ທຸກຄ່າໃນແອັບແມ່ນຕົວຢ່າງສຳລັບການຮຽນຮູ້. ຫ້າມໃຊ້ເພື່ອເລືອກພື້ນທີ່ປູກຈິງ.

## Explore the demo

- Inspect a distribution or click a tile to compare two illustrative coffee scores.
- Change rainfall, temperature, soil pH and dry months in the simulator.
- Test dry-season sensitivity, inspect linear SHAP contributions and download a synthetic CSV.

The app creates 648 examples in memory with a fixed seed. Province names are filter labels. The diagram is schematic and contains no farm locations. Curves and coefficients were chosen for teaching. The linear regression learns from synthetic scores, and the SHAP values use an independent-feature assumption. No field measurements, production models, credentials or private files are required.

## Run locally

Use Python 3.12 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
