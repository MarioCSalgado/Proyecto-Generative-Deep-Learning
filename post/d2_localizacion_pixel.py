"""D2 - Localizacion por pixel con el contrafactual de D1 (sin reentrenar).

Sobre la imagen completa, en los bloques de TEST: ventanas de 64 x 64 px con paso 32 (cada pixel promedia las hasta 4
ventanas validas que lo cubren). Para cada ventana, D1 genera K = 8 futuros sanos de otono 2023 desde el verano 22-23 y se
mide por pixel: caida de NBR respecto de lo esperado (esperado - real), error cuadratico NBR (como el MemAE de A2) y |z| NBR.
Evaluacion: el protocolo de A2 (celda "# A2 - Evaluacion por pixel"): pixeles de arboles, interior (>= 80 % de arboles en
64 px) y borde, etiquetas dNBR y MODIS, muestra de hasta 100.000 pixeles por tile y zona, sin IC. Se agregan, sobre los
mismos pixeles, el MemAE de A2 (una fecha), -NDVI y la base honesta de dos fechas: caida de NDVI del pixel (verano -> otono).
OJO: la etiqueta dNBR es la caida de NBR entre las mismas dos fechas (casi circular para D1): la etiqueta principal es MODIS.

Uso (desde la raiz):  python post/d2_localizacion_pixel.py
"""
import os
import sys

if "XT" not in globals():          # carga el contexto del notebook y las definiciones + modelo de D1, y se re-ejecuta
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from contexto import cargar, cc, POST_DIR
    _ns = cargar([p for p in cc.PLANES["t1"] if p[0] != "marcador"] + [("todo", 119), ("defs", 108, ["T_DIF"]),
                                                                       ("defs", 90, ["MAPA_DIR", "PASO_A2", "SUB_A2"])])
    _d1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_difusion_cond.py")
    _ns.update(POST_DIR=POST_DIR, MODO="lib", __file__=_d1)
    exec(compile(open(_d1, encoding="utf-8").read(), _d1, "exec"), _ns)
    _ns["__file__"] = os.path.abspath(__file__)
    exec(compile(open(__file__, encoding="utf-8").read(), __file__, "exec"), _ns)
    sys.exit()

PASO_D2, K_D2, PASOS_D2, BS_D2 = 32, 8, 25, 256
MAPA_D2 = os.path.join(POST_DIR, "mapas")
os.makedirs(MAPA_D2, exist_ok=True)
J_PRE, J_POS = CLAVES_T.index("preV"), CLAVES_T.index("post")


def mascara_test(tile, H, W):
    lado = BLOQUE * P
    m = np.zeros((H, W), bool)
    for bf in range(-(-H // lado)):
        for bc in range(-(-W // lado)):
            if asignar_split(tile, bf, bc) == "test":
                m[bf * lado:(bf + 1) * lado, bc * lado:(bc + 1) * lado] = True
    return m


@torch.no_grad()
def mapa_d1_tile(path):
    # (3, H, W): caida NBR vs. esperado, error^2 NBR y |z| NBR por pixel (NaN fuera de las ventanas de test validas)
    tile = os.path.splitext(os.path.basename(path))[0]
    with rasterio.open(path) as src:
        A = src.read([1, 2, 3, 7, 8, 9, 11]).astype(np.float32)          # verano 22-23 (3), otono 2023 (3), arboles
    H, W = A.shape[1:]
    malo = (A[:6] == NODATA).any(0)
    test = mascara_test(tile, H, W)
    arbol = A[6] == 1
    esc, mu, sd = (t_[0, :3].cpu().numpy() for t_ in (_esc_t, _mu_t, _sd_t))
    X = np.concatenate([(A[:3] / esc - mu) / sd, (A[3:6] / esc - mu) / sd])
    X[:, malo] = 0
    del A
    # Ventanas completamente en test, sin sin-dato y con algun arbol
    pos = [(r, c) for r in range(0, H - P + 1, PASO_D2) for c in range(0, W - P + 1, PASO_D2)
           if test[r:r + P, c:c + P].all() and not malo[r:r + P, c:c + P].any() and arbol[r:r + P, c:c + P].any()]
    T = torch.from_numpy(X).to(DEV)
    del X
    suma, cuenta = torch.zeros(3, H, W, device=DEV), torch.zeros(H, W, device=DEV)
    est = est_t(np.full(BS_D2, J_PRE), np.full(BS_D2, J_POS))
    for b in range(0, len(pos), BS_D2):
        pb = pos[b:b + BS_D2]
        v = torch.stack([T[:, r:r + P, c:c + P] for r, c in pb])        # (n, 6, P, P)
        xa, xb = v[:, :3], v[:, 3:]
        M = muestrear_d1(DIF_D1, xa, est[:len(pb)], K_D2, PASOS_D2, seed=b)[:, :, 1]   # NBR (k, n, P, P)
        m_, s_ = M.mean(0), M.std(0)
        y = xb[:, 1]
        capas = torch.stack([(m_ - y) * _sd_t[0, 1], ((y - m_) * _sd_t[0, 1]) ** 2, (y - m_).abs() / (s_ + 0.05)], 1)
        for (r, c), cap in zip(pb, capas):
            suma[:, r:r + P, c:c + P] += cap
            cuenta[r:r + P, c:c + P] += 1
    out = (suma / cuenta).cpu().numpy()
    out[:, cuenta.cpu().numpy() == 0] = np.nan
    return out, len(pos)


t0 = time.time()
rng_d2 = np.random.default_rng(0)
partes = []
for path in TIFS:
    tile = os.path.splitext(os.path.basename(path))[0]
    sal = os.path.join(MAPA_D2, f"D2_d1_caidaNBR_10m-{tile}.tif")
    if os.path.exists(sal):
        with rasterio.open(sal) as s:
            D1m = s.read([1, 2, 3])
        n_v = -1
    else:
        D1m, n_v = mapa_d1_tile(path)
        with rasterio.open(path) as src:
            perfil = dict(driver="GTiff", height=src.height, width=src.width, count=3, dtype="float32", crs=src.crs,
                          transform=src.transform, nodata=np.nan, compress="deflate")
        with rasterio.open(sal, "w", **perfil) as d:
            d.write(D1m.astype(np.float32))
    with rasterio.open(os.path.join(MAPA_DIR, f"A2_memae_errorNBR_10m-{tile}.tif")) as s:
        err = s.read(1)
    with rasterio.open(path) as src:
        B = src.read([1, 7, 11, 12, 13])                                  # NDVI verano y otono, arboles, dNBR, MODIS
    nd0, nd1 = (np.where(B[i] == NODATA, np.nan, B[i] / 1e4).astype(np.float32) for i in (0, 1))
    f_arbol = uniform_filter((B[2] == 1).astype(np.float32), P, mode="nearest")
    capas = {"D1: caída NBR vs. esperado (píxel)": D1m[0], "D1: caída NBR vs. esperado (64 px)": suavizar(D1m[0]),
             "D1: error NBR (píxel)": D1m[1], "D1: |z| NBR (píxel)": D1m[2],
             "MemAE una fecha: error NBR (píxel)": err, "MemAE una fecha: error NBR (64 px)": suavizar(err),
             "−NDVI (píxel)": -nd1, "−NDVI (64 px)": -suavizar(nd1),
             "Caída de NDVI verano → otoño (píxel)": nd0 - nd1, "Caída de NDVI verano → otoño (64 px)": suavizar(nd0 - nd1)}
    ok = ((B[2] == 1) & ~np.isnan(D1m[0]) & ~np.isnan(err) & ~np.isnan(nd0) & ~np.isnan(nd1)
          & ((B[3] == 1) | (B[4] == 1) | ((B[3] == 0) & (B[4] == 0))))
    for zona, m in [("interior (≥ 80 % árboles)", ok & (f_arbol >= 0.8)), ("borde (< 80 % árboles)", ok & (f_arbol < 0.8))]:
        j = np.flatnonzero(m)
        j = rng_d2.choice(j, min(len(j), 100_000), replace=False) if len(j) else j
        partes.append(pd.DataFrame(dict(tile=tile, zona=zona, q_dnbr=B[3].ravel()[j], q_modis=B[4].ravel()[j],
                                        **{k: v.ravel()[j] for k, v in capas.items()})))
    print(f"  {tile[-21:]}: {n_v} ventanas D1, {int(ok.sum()):,} pixeles evaluables ({(time.time() - t0) / 60:.1f} min)".replace(",", "."),
          flush=True)
    del D1m, err, B, nd0, nd1, f_arbol, capas

PIX = pd.concat(partes, ignore_index=True)
PUNT = [c for c in PIX.columns if c not in ("tile", "zona", "q_dnbr", "q_modis")]
filas = []
for zona, t in [("todos", PIX)] + list(PIX.groupby("zona")):
    for et, col_ in [("MODIS", "q_modis"), ("dNBR", "q_dnbr")]:
        m = ((t.q_dnbr == 0) & (t.q_modis == 0)) | (t[col_] == 1)
        y = (t[col_][m] == 1).astype(int)
        for p in PUNT:
            filas.append(dict(zona=zona, etiqueta=et, puntaje=p, auroc=roc_auc_score(y, t[p][m]), n=int(m.sum()),
                              pct_quemado=100 * y.mean()))
D2 = pd.DataFrame(filas)
D2.to_csv(os.path.join(POST_DIR, "D2_auroc_pixel.csv"), index=False)
print(f"Pixeles evaluados (muestra): {len(PIX):,} en {(time.time() - t0) / 60:.1f} min".replace(",", "."))
display(D2.pivot_table(index="puntaje", columns=["etiqueta", "zona"], values="auroc", sort=False).round(3))
# Control: los AUROC del MemAE y de -NDVI deben parecerse a los de A2 (runs/A2_auroc_pixel.csv), salvo por la muestra
a2 = pd.read_csv(os.path.join(RUN_DIR, "A2_auroc_pixel.csv"))
print("A2 (referencia, sus propios pixeles):")
display(a2.pivot_table(index="puntaje", columns=["etiqueta", "zona"], values="auroc", sort=False).round(3))


def figura_d2():
    # Bloque de test de 5 km con mas borde de incendio en zona arbolada (max de f (1 - f) de dNBR)
    mejor = None
    for path in TIFS:
        tile = os.path.splitext(os.path.basename(path))[0]
        with rasterio.open(os.path.join(MAPA_D2, f"D2_d1_caidaNBR_10m-{tile}.tif")) as s:
            d1 = s.read(1)
        with rasterio.open(path) as src:
            q, a = src.read(12), src.read(11)
        lado = BLOQUE * P
        for r in range(0, d1.shape[0] - lado + 1, lado):
            for c in range(0, d1.shape[1] - lado + 1, lado):
                v = ~np.isnan(d1[r:r + lado, c:c + lado])
                if v.mean() < 0.9:
                    continue
                f = (q[r:r + lado, c:c + lado] == 1).mean()
                s_ = f * (1 - f) * (a[r:r + lado, c:c + lado] == 1).mean()
                if mejor is None or s_ > mejor[0]:
                    mejor = (s_, path, tile, r, c)
    _, path, tile, r, c = mejor
    lado = BLOQUE * P
    win = rasterio.windows.Window(c, r, lado, lado)
    with rasterio.open(path) as src:
        Bz = src.read([2, 8, 11, 12, 13], window=win).astype(np.float32)
    with rasterio.open(os.path.join(MAPA_D2, f"D2_d1_caidaNBR_10m-{tile}.tif")) as s:
        d1 = s.read(1, window=win)
    with rasterio.open(os.path.join(MAPA_DIR, f"A2_memae_errorNBR_10m-{tile}.tif")) as s:
        err = s.read(1, window=win)
    arb = Bz[2] == 1
    paneles = [("NBR verano 22-23", Bz[0] / 1e4, "RdYlGn", (-0.3, 0.8)), ("NBR otoño 2023", Bz[1] / 1e4, "RdYlGn", (-0.3, 0.8)),
               ("Quemado según MODIS", Bz[4], "Greys", (0, 1)), ("Quemado según dNBR", Bz[3], "Greys", (0, 1)),
               ("MemAE una fecha: error NBR", np.where(arb, err, np.nan), "magma", tuple(np.nanpercentile(err[arb], [2, 98]))),
               ("D1: caída NBR vs. esperado", np.where(arb, d1, np.nan), "magma", (0, np.nanpercentile(d1[arb], 98)))]
    fig, ax = plt.subplots(2, 3, figsize=(13, 9))
    for a_, (tit, im, cm, lim) in zip(ax.ravel(), paneles):
        a_.set_facecolor("#cfcfcf")
        a_.imshow(im, cmap=cm, vmin=lim[0], vmax=lim[1], interpolation="nearest")
        a_.set_title(tit, fontsize=10); a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f"D2: localización a 10 m en un bloque de test de 5 × 5 km con borde de incendio (gris = sin árboles)")
    fig.tight_layout()
    os.makedirs(os.path.join("post", "figs"), exist_ok=True)
    fig.savefig(os.path.join("post", "figs", "D2_localizacion.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


import rasterio.windows  # noqa: E402
figura_d2()
print("Figura: post/figs/D2_localizacion.png")
