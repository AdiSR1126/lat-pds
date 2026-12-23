import json, math, os
import numpy as np
from scipy import stats, special
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

def q(a, b):
    return f'<span class="q"><span>{a}</span><span>{b}</span></span>'

def fm(v):
    if not math.isfinite(v):
        return "∞"
    return f"{v:.6g}"

# kunci: (nama, diskrit, soal contoh, [(param, label, contoh)], x contoh, rumus)
D = {
 "binomial": ("Binomial", True, "Koin dilempar 10 kali. Peluang tepat 5 gambar?", [("n","Jumlah percobaan n",10),("p","Peluang sukses p",.5)], 5, "P(X=k) = C(n,k) p<sup>k</sup>(1−p)<sup>n−k</sup>"),
 "hyper": ("Hipergeometrik", True, "50 lampu, 5 cacat, diambil 10. Peluang tepat 1 cacat?", [("N","Populasi N",50),("K","Sukses di populasi K",5),("n","Sampel n",10)], 1, "P(X=k) = "+q("C(K,k) C(N−K,n−k)","C(N,n)")),
 "geo": ("Geometrik", True, "Peluang sukses 0,2. Peluang sukses pertama di percobaan ke-3?", [("p","Peluang sukses p",.2)], 3, "P(X=k) = (1−p)<sup>k−1</sup> p"),
 "poisson": ("Poisson", True, "Rata-rata 4 pelanggan per jam. Peluang tepat 2?", [("l","Rata-rata λ",4)], 2, "P(X=k) = "+q("e<sup>−λ</sup> λ<sup>k</sup>","k!")),
 "normal": ("Normal", False, "Tinggi rata-rata 165 cm, simpangan baku 7. Peluang ≤ 172 cm?", [("mu","Rata-rata μ",165),("sd","Simpangan baku σ",7)], 172, "f(x) = "+q("1","σ√(2π)")+" e<sup>−(x−μ)²/2σ²</sup>"),
 "uniform": ("Uniform", False, "Bus datang merata 0–15 menit. Peluang menunggu ≤ 5 menit?", [("a","Batas bawah a",0),("b","Batas atas b",15)], 5, "F(x) = "+q("x−a","b−a")),
 "gamma": ("Gamma", False, "Bentuk 3, skala 2 jam. Peluang selesai ≤ 8 jam?", [("a","Bentuk α",3),("t","Skala θ",2)], 8, "f(x) = "+q("x<sup>α−1</sup> e<sup>−x/θ</sup>","Γ(α) θ<sup>α</sup>")),
 "beta": ("Beta", False, "Proporsi lolos uji Beta(8,2). Peluang ≤ 0,7?", [("a","α",8),("b","β",2)], .7, "f(x) = "+q("x<sup>α−1</sup>(1−x)<sup>β−1</sup>","B(α,β)")),
}

def buat(key, v, x):
    """Kembalikan (distribusi scipy, langkah khusus)."""
    def cek(syarat, pesan):
        if not syarat:
            raise ValueError(pesan)
    C = lambda a, b: special.comb(a, b)
    if D[key][1]:
        cek(x == int(x), "k harus bilangan bulat.")
        x = int(x)
    if key == "binomial":
        n, p = v["n"], v["p"]
        cek(n == int(n) and 1 <= n <= 1000 and 0 <= p <= 1, "n bulat 1–1000, p antara 0 dan 1.")
        n = int(n)
        return stats.binom(n, p), [f"C({n},{x}) = {fm(C(n,x))}", f"P(X={x}) = {fm(C(n,x))} × {p:g}<sup>{x}</sup> × {fm(1-p)}<sup>{n-x}</sup>"]
    if key == "hyper":
        cek(all(v[i] == int(v[i]) for i in v), "N, K, n harus bulat.")
        N, K, n = int(v["N"]), int(v["K"]), int(v["n"])
        cek(0 < N <= 5000 and 0 <= K <= N and 1 <= n <= N, "N maksimal 5000; K dan n tidak melebihi N.")
        return stats.hypergeom(N, K, n), [f"C({K},{x}) = {fm(C(K,x))}; C({N-K},{n-x}) = {fm(C(N-K,n-x))}; C({N},{n}) = {fm(C(N,n))}", "Kalikan dua kombinasi pertama, lalu bagi dengan C(N,n)."]
    if key == "geo":
        p = v["p"]
        cek(.005 <= p <= 1, "p antara 0,005 dan 1.")
        return stats.geom(p), [f"Gagal {x-1} kali lalu sukses: {fm(1-p)}<sup>{x-1}</sup> × {p:g}"]
    if key == "poisson":
        l = v["l"]
        cek(0 < l <= 500, "λ lebih dari 0, maksimal 500.")
        return stats.poisson(l), [f"P(X={x}) = "+q(f"e<sup>−{l:g}</sup> × {l:g}<sup>{x}</sup>", f"{x}!")]
    if key == "normal":
        m, s = v["mu"], v["sd"]
        cek(s > 0, "σ harus lebih dari 0.")
        z = (x-m)/s
        return stats.norm(m, s), [f"z = "+q(f"{x:g} − {m:g}", f"{s:g}")+f" = {fm(z)}", f"Cari Φ({fm(z)}) pada kurva normal baku."]
    if key == "uniform":
        a, b = v["a"], v["b"]
        cek(b > a, "b harus lebih besar dari a.")
        return stats.uniform(a, b-a), [f"F({x:g}) = "+q(f"{x:g} − {a:g}", f"{b-a:g}")+", dibatasi 0 sampai 1"]
    a = v["a"]
    if key == "gamma":
        t = v["t"]
        cek(0 < a <= 500 and t > 0, "α antara 0 dan 500, θ lebih dari 0.")
        return stats.gamma(a, scale=t), [f"Γ({a:g}) = {fm(special.gamma(a))}", f"F({x:g}) = gamma tak lengkap teregulasi P({a:g}, {fm(x/t)})"]
    b = v["b"]
    cek(0 < a <= 500 and 0 < b <= 500, "α dan β antara 0 dan 500.")
    return stats.beta(a, b), [f"B({a:g},{b:g}) = {fm(special.beta(a,b))}", f"F({x:g}) = beta tak lengkap teregulasi I<sub>x</sub>(α,β)"]

@app.get("/")
def index():
    return render_template("index.html", daftar=D)

@app.post("/api/hitung")
def hitung():
    try:
        data = request.get_json()
        key = data["jenis"]
        nama, diskrit, _, params, _, rumus = D[key]
        v = {p[0]: float(data["param"][p[0]]) for p in params}
        x = float(data["x"])
        if not all(map(math.isfinite, [x, *v.values()])):
            raise ValueError("Angka tidak valid.")
        dist, khusus = buat(key, v, x)
    except (KeyError, TypeError):
        return jsonify(error="Isi semua kolom dengan angka."), 400
    except ValueError as e:
        return jsonify(error=str(e)), 400
    le = float(dist.cdf(x))
    mean, var = map(float, dist.stats("mv"))
    sim = dist.rvs(size=5000)
    if diskrit:
        x = int(x)
        lo, hi = int(dist.ppf(.0005)), int(dist.ppf(.9995))
        lo, hi = max(lo, int(dist.support()[0])), max(hi, lo)
        xs = np.arange(lo, hi+1)
        ys = dist.pmf(xs)
        eq = float(dist.pmf(x))
        hasil = [(f"P(X = {x})", eq), (f"P(X ≤ {x})", le), (f"P(X ≥ {x})", float(dist.sf(x-1)))]
        lebar = 1
    else:
        lo, hi = float(dist.ppf(.001)), float(dist.ppf(.999))
        lo, hi = min(lo, x), max(hi, x)
        lebar = (hi-lo)/60
        xs = lo + lebar*(np.arange(60)+.5)
        ys = dist.pdf(xs)
        hasil = [(f"P(X ≤ {x:g})", le), (f"P(X > {x:g})", 1-le), (f"f({x:g})", float(dist.pdf(x)))]
    hasil += [("Rata-rata", mean), ("Varians", var), ("Simpangan baku", math.sqrt(var))]
    diket = ", ".join(f"{p[1]} = {v[p[0]]:g}" for p in params)
    langkah = [f"Diketahui: {diket}; nilai dicari = {x:g}", f"Rumus: {rumus}", *khusus,
               *[f"{n} = <b>{fm(n_)}</b>" for n, n_ in hasil[:3]]]
    return jsonify(nama=nama, diskrit=diskrit, x=x, lo=lo, lebar=lebar, le=le, rumus=rumus,
                   titik=[[float(a), float(b)] for a, b in zip(xs, ys)],
                   hasil=[[n, fm(a)] for n, a in hasil], langkah=langkah, sim=sim.tolist(), param=v)

@app.post("/api/ai")
def ai():
    if not os.getenv("GEMINI_API_KEY"):
        return jsonify(error="GEMINI_API_KEY belum diatur di terminal."), 503
    riwayat = (request.get_json() or {}).get("riwayat", [])[-12:]
    if not riwayat:
        return jsonify(error="Hitung minimal satu peluang dulu."), 400
    prompt = ("Kamu dosen statistika. Tulis dalam bahasa Indonesia, teks biasa tanpa markdown: rangkuman seluruh hasil, "
              "satu soal studi kasus per distribusi dengan parameter yang sama, lalu kunci jawaban singkat. "
              "Gunakan hanya angka dari data ini: " + json.dumps(riwayat, ensure_ascii=False))
    from google import genai
    from google.genai import errors
    client = genai.Client()
    kode = "?"
    for model in ("gemini-3.8-flash", "gemini-3.5-flash-lite"):
        try:
            r = client.models.generate_content(model=model, contents=prompt)
            return jsonify(teks=r.text)
        except errors.APIError as e:
            app.logger.exception("AI gagal: %s", model)
            kode = e.code
        except Exception as e:
            app.logger.exception("AI gagal: %s", model)
            kode = type(e).__name__
    return jsonify(error=f"AI gagal dipanggil (kode {kode}). Coba lagi sebentar."), 502

@app.get("/cek")
def cek():
    return jsonify(
        key_terbaca=bool(os.getenv("GEMINI_API_KEY")),
        nama_mirip=[repr(n) for n in os.environ if "GEMINI" in n.upper()],
        lingkungan=os.getenv("VERCEL_ENV"),
        alamat_utama=os.getenv("VERCEL_PROJECT_PRODUCTION_URL"),
    )

if __name__ == "__main__":
    app.run(debug=True)