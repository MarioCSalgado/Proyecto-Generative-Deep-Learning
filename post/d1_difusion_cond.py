"""D1 - Difusion condicional como contrafactual: "como se veria hoy este lugar si siguiera sano".

La UNet de B2b (prediccion v, alfa barra(T) = 0, calendario coseno, EMA) genera los 3 indices de la fecha POSTERIOR de un par;
recibe la fecha PREVIA (3 indices, concatenados a la entrada; sin pendiente, como T2ns) y la estacion de las dos fechas (4
valores sumados al embedding del tiempo). Datos, pares y normalizacion: los de T2 (sanos estables de train, todos los pares
hacia adelante de las 9 fechas, 8 pares por lugar y epoca; normalizacion de E13b). Epoca elegida por la perdida de val (EMA).
Se compara contra T2/T3 en la calidad del futuro esperado (sanos estables de val) y en el banco CP.

Uso (desde la raiz):  python post/d1_difusion_cond.py entrenar   |   python post/d1_difusion_cond.py evaluar
"""
import os
import sys

if "XT" not in globals():          # 1.a pasada: carga el contexto del notebook y se vuelve a ejecutar dentro de el
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from contexto import cargar, cc, POST_DIR
    _ns = cargar([p for p in cc.PLANES["t2c"] if p[0] != "marcador"] + [("defs", 108, ["T_DIF"])])
    _ns.update(POST_DIR=POST_DIR, MODO=sys.argv[1] if len(sys.argv) > 1 else "todo", __file__=os.path.abspath(__file__))
    exec(compile(open(__file__, encoding="utf-8").read(), __file__, "exec"), _ns)
    sys.exit()

CFG_D1 = dict(c=64, mult=[1, 2, 2, 4], n_res=1, atencion=[16, 8], drop=0.1, epocas=100, bs=64, lr=2e-4, ema=0.999, seed=0,
              pred="v", ab_final=0.0, por_lugar=8, n_train=int(len(TR_T1)), n_pares=int(len(PARES_TR)), huella=HUELLA)
NOMBRE_D1 = "D1_difusion_cond"


class UNetCond(UNetDifusion):
    def __init__(self, cfg):
        super().__init__(3, cfg["c"], tuple(cfg["mult"]), cfg["n_res"], tuple(cfg["atencion"]), cfg["drop"])
        self.entrada = nn.Conv2d(6, cfg["c"], 3, padding=1)            # x_t (3) + fecha previa (3)
        self.est = nn.Linear(4, 4 * cfg["c"])

    def forward(self, x, t, cond, est):
        e = self.temb(emb_sinusoidal(t, self.c)) + self.est(est)
        h = self.entrada(torch.cat([x, cond], 1)); hs = [h]
        for b in self.bajada:
            h = b(h, e) if isinstance(b, EtapaUNet) else b(h); hs.append(h)
        for b in self.medio:
            h = b(h, e)
        for b in self.subida:
            h = b(torch.cat([h, hs.pop()], 1), e) if isinstance(b, EtapaUNet) else b(h)
        return self.salida(h)


def lote_d1(Xs, pares, voltear=False):
    xb, xa, est = lote_t(Xs, pares)
    xb, xa = xb[:, :3], xa[:, :3]
    if voltear:                                                    # mismo volteo en las dos fechas
        vh = (torch.rand(len(xb), device=DEV) < 0.5)[:, None, None, None]
        vv = (torch.rand(len(xb), device=DEV) < 0.5)[:, None, None, None]
        xb, xa = (torch.where(vh, v.flip(3), v) for v in (xb, xa))
        xb, xa = (torch.where(vv, v.flip(2), v) for v in (xb, xa))
    return xb, xa, est


# Rango de cada indice en el train (normalizado): la estimacion del parche limpio se recorta a el al muestrear (como B2)
_lo, _hi = [], []
for c_ in range(3):
    v_ = X_TR1[:, :, c_]
    v_ = v_[v_ != NODATA]
    _lo.append(v_.min()); _hi.append(v_.max())
del v_
_n = lambda a: ((torch.tensor(a, dtype=torch.float32, device=DEV)[None, :, None, None] / _esc_t[:, :3]) - _mu_t[:, :3]) / _sd_t[:, :3]
RANGO_D1 = (_n(_lo), _n(_hi))


def entrenar_d1(nombre=NOMBRE_D1, cfg=CFG_D1):
    ruta = os.path.join(POST_DIR, nombre)
    red = UNetCond(cfg).to(DEV)
    dif = Difusion(red, cfg)
    if os.path.exists(ruta + ".pt") and json.load(open(ruta + ".json"))["cfg"] == cfg:
        red.load_state_dict(torch.load(ruta + ".pt", map_location=DEV, weights_only=True))
        J = json.load(open(ruta + ".json"))
        print(f"[{nombre}] reutilizado: mejor epoca {J['mejor_epoca']}, perdida val {J['perdida_val']:.4f}")
        return dif, J
    torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
    # Perdida de validacion con pares, ruido y tiempos fijos (los mismos en cada epoca)
    g = torch.Generator().manual_seed(0)
    p_va = PARES_VA[np.sort(torch.randperm(len(PARES_VA), generator=g)[:1024].numpy())]
    T_va = torch.linspace(1, T_DIF, len(p_va)).round().long()
    E_va = torch.randn((len(p_va), 3, P, P), generator=g)
    ema = copy.deepcopy(red).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(red.parameters(), lr=cfg["lr"], weight_decay=0.0)
    escala = torch.amp.GradScaler()
    hist, mejor, mejor_ep, ep0, seg0 = [], float("inf"), 0, 1, 0.0
    if os.path.exists(ruta + "_ckpt.pt"):                          # retoma si el entrenamiento se corto
        ck = torch.load(ruta + "_ckpt.pt", map_location=DEV, weights_only=False)
        if ck["cfg"] == cfg:
            red.load_state_dict(ck["red"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
            escala.load_state_dict(ck["escala"]); torch.set_rng_state(ck["rng"].cpu()); rng.bit_generator.state = ck["rng_np"]
            hist, mejor, mejor_ep, ep0, seg0 = ck["hist"], ck["mejor"], ck["mejor_ep"], ck["ep"] + 1, ck["segundos"]
            print(f"[{nombre}] retoma desde la epoca {ep0}")

    @torch.no_grad()
    def perdida_val(r):
        tot = 0.0
        for i in range(0, len(p_va), 128):
            xb, xa, est = lote_d1(X_VA1, p_va[i:i + 128])
            t, e = T_va[i:i + 128].to(DEV), E_va[i:i + 128].to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                tot += F.mse_loss(r(dif.ruidoso(xb, t, e), t, xa, est).float(), dif.objetivo(xb, t, e), reduction="sum").item()
        return tot / E_va.numel()

    t0 = time.time() - seg0
    torch.backends.cudnn.benchmark = True
    for ep in range(ep0, cfg["epocas"] + 1):
        red.train(); tot = n = 0
        perm = rng.choice(len(PARES_TR), size=min(len(PARES_TR), cfg["por_lugar"] * len(TR_T1)), replace=False)
        for b in range(0, len(perm), cfg["bs"]):
            xb, xa, est = lote_d1(X_TR1, PARES_TR[perm[b:b + cfg["bs"]]], voltear=True)
            t = torch.randint(1, T_DIF + 1, (len(xb),), device=DEV)
            e = torch.randn_like(xb)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                loss = F.mse_loss(red(dif.ruidoso(xb, t, e), t, xa, est).float(), dif.objetivo(xb, t, e))
            opt.zero_grad(set_to_none=True); escala.scale(loss).backward()
            escala.unscale_(opt); torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
            escala.step(opt); escala.update()
            with torch.no_grad():
                for a_, b_ in zip(ema.parameters(), red.parameters()):
                    a_.lerp_(b_, 1 - cfg["ema"])
            tot += loss.item() * len(xb); n += len(xb)
        val = perdida_val(ema)
        hist.append(dict(epoca=ep, perdida_train=tot / n, perdida_val=val, segundos=round(time.time() - t0, 1)))
        if val < mejor:
            mejor, mejor_ep = val, ep
            torch.save(ema.state_dict(), ruta + "_mejor.pt")
        if ep == 1 or ep % 5 == 0 or ep == cfg["epocas"]:
            print(f"[{nombre}] ep {ep:3d} | perdida train {tot / n:.4f} | val (EMA) {val:.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)
            torch.save(dict(red=red.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), escala=escala.state_dict(),
                            rng=torch.get_rng_state(), rng_np=rng.bit_generator.state, hist=hist, mejor=mejor,
                            mejor_ep=mejor_ep, ep=ep, cfg=cfg, segundos=time.time() - t0), ruta + "_ckpt.pt")
    red.load_state_dict(torch.load(ruta + "_mejor.pt", map_location=DEV, weights_only=True))
    torch.save(red.state_dict(), ruta + ".pt")
    J = dict(cfg=cfg, mejor_epoca=mejor_ep, perdida_val=mejor, historial=hist, segundos=round(time.time() - t0, 1),
             parametros=sum(p.numel() for p in red.parameters()))
    json.dump(J, open(ruta + ".json", "w"), indent=1)
    os.remove(ruta + "_ckpt.pt"); os.remove(ruta + "_mejor.pt")
    print(f"[{nombre}] mejor epoca {mejor_ep} de {cfg['epocas']}, perdida val {mejor:.4f}, {J['segundos'] / 60:.0f} min, "
          f"{J['parametros']:,} parametros".replace(",", "."))
    return dif, J


@torch.no_grad()
def muestrear_d1(dif, xa, est, k=8, pasos=25, eta=1.0, seed=0):
    # (k, B, 3, H, W): k futuros sanos desde la fecha previa (xa normalizada, 3 indices). eta = 1: ancestral con `pasos` pasos
    red, ab = dif.red.eval(), dif.ab
    g = torch.Generator(device=DEV).manual_seed(seed)
    ts = torch.linspace(T_DIF, 0, pasos + 1).round().long().tolist()
    out = []
    for _ in range(k):
        x = torch.randn((len(xa), 3, P, P), device=DEV, generator=g)
        for a, b in zip(ts[:-1], ts[1:]):
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                sal = red(x, torch.full((len(x),), a, device=DEV), xa, est).float()
            x0p = torch.maximum(torch.minimum(dif.x0_estimado(x, a, sal), RANGO_D1[1]), RANGO_D1[0])
            eps = (x - ab[a].sqrt() * x0p) / (1 - ab[a]).sqrt()
            sig = eta * ((1 - ab[b]) / (1 - ab[a]) * (1 - ab[a] / ab[b])).clamp_min(0).sqrt()
            x = ab[b].sqrt() * x0p + (1 - ab[b] - sig ** 2).clamp_min(0).sqrt() * eps
            if eta > 0 and b > 0:
                x = x + sig * torch.randn(x.shape, device=DEV, generator=g)
        out.append(x)
    return torch.stack(out)


def cuantil(M, q):
    # = torch.quantile(M, q, dim=0) (interpolacion lineal), sin su limite de 16 M de elementos
    s, pos = M.sort(0).values, q * (len(M) - 1)
    i = int(pos)
    return s[i] + (pos - i) * (s[min(i + 1, len(M) - 1)] - s[i])


_m = torch.randn(8, 5, 3)
assert all(torch.allclose(cuantil(_m, q), torch.quantile(_m, q, dim=0), atol=1e-6) for q in (0.05, 0.5, 0.95))


def puntajes_muestras(M, y):
    # Puntajes de anomalia del real y (B, 3) frente a k futuros sanos M (k, B, 3): error vs. la media, |z| con la
    # desviacion entre muestras y fraccion de pixeles fuera del rango p5-p95 de las muestras
    mu, sd = M.mean(0), M.std(0)
    lo, hi = cuantil(M, 0.05), cuantil(M, 0.95)
    z = ((y - mu).abs() / (sd + 0.05)).mean((2, 3))                                    # (B, 3); 0,05 evita dividir por ~0
    fuera = ((y < lo) | (y > hi)).float().mean((1, 2, 3))
    return mu, ((mu - y) ** 2).mean((2, 3)), {"|z| NBR": z[:, 1], "|z| 3 índices": z.mean(1), "fuera de p5–p95": fuera}


class D1Banco(nn.Module):
    """Adaptador al banco CP: model(x_post, x_prev, est)[0] = media de k futuros sanos (+ la pendiente copiada de la
    previa, como T2ns), y puntajes_extra con |z| y la fraccion fuera de p5-p95. El banco llama primero a forward y
    despues a puntajes_extra con los mismos lotes: los puntajes se guardan para no muestrear dos veces."""

    def __init__(self, dif, k=8, pasos=25):
        super().__init__()
        self.dif, self.k, self.pasos, self._cache = dif, k, pasos, {}
        self.red = dif.red

    @staticmethod
    def _clave(x, x_pre):
        return (len(x), round(float(x_pre[:, :3].double().sum()), 2), round(float(x[:, :3].double().sum()), 2))

    @torch.no_grad()
    def forward(self, x, x_pre, est):
        clave = self._clave(x, x_pre)
        M = muestrear_d1(self.dif, x_pre[:, :3], est, self.k, self.pasos, seed=abs(hash(clave)) % 2 ** 31)
        mu, e, S = puntajes_muestras(M, x[:, :3])
        self._cache[clave] = (S, e)
        return torch.cat([mu, x_pre[:, 3:4]], 1), None, None

    @torch.no_grad()
    def puntajes_extra(self, x, x_pre, est):
        clave = self._clave(x, x_pre)
        if clave not in self._cache:
            self(x, x_pre, est)
        return self._cache.pop(clave)


K_T3_ = 3                                                        # fechas de contexto de T3 (para la persistencia estacional)
PARES_CAL_D1 = [("post", "otoO24"), ("otoO24", "otoO25"), ("otoO25", "otoO26"), ("verV25", "otoO25"), ("otoO24", "verV25"),
                ("preV", "post")]


@torch.no_grad()
def calidad_d1(dif, sel, a, b, pasos, k=8, bs=128, seed=0):
    ja, jb = CLAVES_T.index(a), CLAVES_T.index(b)
    mismas = [ja - m for m in range(K_T3_) if ja - m >= 0 and VER_NP[ja - m] == VER_NP[jb]]
    R = {n: [] for n in ["copiar la previa", "persistencia estacional", "D1 esperado", "cobertura", "cobertura nominal",
                         "diversidad"]}
    for s in range(0, len(sel), bs):
        idx = sel[s:s + bs]
        xb, xa = norm_t(x4_t(b, idx))[:, :3], norm_t(x4_t(a, idx))
        est = est_t(np.full(len(idx), ja), np.full(len(idx), jb))
        pe = torch.stack([norm_t(x4_t(CLAVES_T[d], idx)) for d in mismas]).mean(0)[:, :3] if mismas else xa[:, :3]
        M = muestrear_d1(dif, xa[:, :3], est, k + 1, pasos, seed=seed + s)
        Mk, propia = M[:k], M[k]                                 # la muestra k+1 hace de "real" perfectamente calibrado
        lo, hi = cuantil(Mk, 0.05), cuantil(Mk, 0.95)
        for n, pred in [("copiar la previa", xa[:, :3]), ("persistencia estacional", pe), ("D1 esperado", Mk.mean(0))]:
            R[n].append(((pred - xb) ** 2).mean((1, 2, 3)).cpu())
        R["cobertura"].append(((xb >= lo) & (xb <= hi)).float().mean((1, 2, 3)).cpu())
        R["cobertura nominal"].append(((propia >= lo) & (propia <= hi)).float().mean((1, 2, 3)).cpu())
        R["diversidad"].append(Mk.std(0).mean((1, 2, 3)).cpu())
    return dict(par=f"{FECHAS_T[a]} → {FECHAS_T[b]}", pasos=pasos, n=len(sel),
                **{(f"error: {n}" if n in ("copiar la previa", "persistencia estacional", "D1 esperado") else n):
                   float(torch.cat(v).mean()) for n, v in R.items()})


def evaluar_d1(dif):
    t0 = time.time()
    # (1) Calidad del futuro esperado en sanos estables de val, con 25 y 50 pasos. Regla fijada antes: se elige el numero de
    # pasos con menor error medio de la media de las muestras en los 6 pares; si difieren < 1 %, el de menos pasos.
    filas = [calidad_d1(dif, np.where(SANO_EST_T & (SP_T == "val") & ok_par(a, b))[0], a, b, pasos)
             for pasos in (25, 50) for a, b in PARES_CAL_D1]
    CAL = pd.DataFrame(filas)
    t3 = pd.read_csv(os.path.join(RUN_DIR, "T3_calidad_condicional.csv"))
    ctrl = np.abs(CAL[CAL.pasos == 25]["error: copiar la previa"].values - t3["error: copiar la previa"].values).max()
    print(f"Control: 'copiar la previa' igual a la de T3 (dif. max {ctrl:.1e})")
    assert ctrl < 1e-4
    err = CAL.groupby("pasos")["error: D1 esperado"].mean()
    PASOS = 50 if err[50] < 0.99 * err[25] else 25
    CAL = CAL.merge(t3[["par", "error: T2 esperado", "error: T3 esperado", "cobertura p5-p95: T2 esperado",
                        "cobertura p5-p95: T3 esperado"]], on="par")
    CAL.to_csv(os.path.join(POST_DIR, "D1_calidad_condicional.csv"), index=False)
    print(f"Calidad en {(time.time() - t0) / 60:.1f} min. Error medio de la media de las muestras: {err.round(4).to_dict()} "
          f"-> pasos elegidos (val): {PASOS}")
    display(CAL[CAL.pasos == PASOS].set_index("par").drop(columns="pasos").round(4).T)

    # (2) Banco CP con D1 (los CSV van a post/runs; las filas de bases deben salir iguales a CP5)
    run_dir = globals()["RUN_DIR"]
    globals()["RUN_DIR"] = POST_DIR
    try:
        RES, TAB, SON = correr_banco("D1", {"D1 difusión cond.": D1Banco(dif, 8, PASOS)})
    finally:
        globals()["RUN_DIR"] = run_dir
    cp5 = pd.read_csv(os.path.join(run_dir, "CP5_banco.csv"))
    m_ = cp5.merge(RES, on=["pregunta", "puntaje"], suffixes=("_cp5", "_d1"))
    print(f"Control: {len(m_)} filas de CP5 repetidas; diferencia maxima {np.nanmax(np.abs(m_.auroc_cp5 - m_.auroc_d1)):.2e}")
    comp = pd.concat([cp5[cp5.puntaje.str.startswith(("T2ns calibrado", "Base: caída de NDVI corregida",
                                                      "Base: forma del cambio"))],
                      RES[RES.puntaje.str.startswith("D1")]])
    tab = comp.pivot_table(index="puntaje", columns="pregunta", values="auroc", sort=False)
    ses_ = [c for c in tab.columns if c.startswith("3.")]
    tab.insert(2, "3. peor |sesgo − 0,5|", (tab[ses_] - 0.5).abs().max(axis=1))
    tab = tab.drop(columns=ses_)
    tab.to_csv(os.path.join(POST_DIR, "D1_vs_T2ns.csv"))
    print("D1 contra T2ns calibrado y las mejores bases (CP5):")
    display(tab.round(3))
    print(f"Evaluacion completa en {(time.time() - t0) / 60:.1f} min")
    return PASOS


def figura_d1(dif, pasos, k=8):
    # Contrafactuales con los mismos 4 ejemplos y la misma regla que la figura 54 de T2
    if "RALO_T" not in globals():
        llenar_corr_t(); grupos_cp()
    rng_cf = np.random.default_rng(0)
    EJ = {}
    z_inc = np.where(INC_AMPLIO_T & VT_T & ok_par(*PAR_INC_OO) & (etiquetas(D, "ref")[IP_ALL] == 1))[0]
    EJ["incendio 2023"] = (rng_cf.choice(z_inc), *PAR_INC_OO)
    z_tal = np.where(TALA_T_AMPLIA[2024] & VT_T & ok_par(*PAR_TALA_OO[2024]))[0]
    z_tal = z_tal[np.argsort(-(perdida_h(2024, 2024)[IP_ALL][z_tal]))][:5]
    EJ["tala 2024"] = (rng_cf.choice(z_tal), *PAR_TALA_OO[2024])
    EJ["bosque ralo estable"] = (rng_cf.choice(np.where(RALO_T & VT_T & ok_par(*PAR_INC_OO))[0]), *PAR_INC_OO)
    EJ["sano normal"] = (rng_cf.choice(np.where(SANO_NORMAL_T & VT_T & ok_par(*PAR_INC_OO))[0]), *PAR_INC_OO)
    cols = ["previa", "posterior real", "esperado D1 (media de 8)", "muestra 1", "muestra 2", "incertidumbre (desv.)",
            "real − esperado"]
    fig, ax = plt.subplots(len(EJ) * 2, len(cols), figsize=(14, 16))
    fis = lambda t: (t * _sd_t[:, :3] + _mu_t[:, :3]).cpu().numpy()          # a unidades fisicas
    for r, (nom, (k_, a, b)) in enumerate(EJ.items()):
        idx = np.array([k_])
        ja, jb = CLAVES_T.index(a), CLAVES_T.index(b)
        xa, xb = norm_t(x4_t(a, idx))[:, :3], norm_t(x4_t(b, idx))[:, :3]
        M = muestrear_d1(dif, xa, est_t(np.full(1, ja), np.full(1, jb)), k, pasos, seed=1)
        ra, rb, Mf = fis(xa)[0], fis(xb)[0], np.stack([fis(m)[0] for m in M])
        for c, (ch, cm, lim) in enumerate([(0, "Greens", (0, 1)), (1, "RdYlGn", (-0.3, 0.8))]):
            fila = 2 * r + c
            esp = Mf[:, ch].mean(0)
            imgs = [ra[ch], rb[ch], esp, Mf[0, ch], Mf[1, ch], Mf[:, ch].std(0), rb[ch] - esp]
            for j, im in enumerate(imgs):
                a_ = ax[fila, j]
                if j < 5:
                    a_.imshow(im, cmap=cm, vmin=lim[0], vmax=lim[1])
                elif j == 5:
                    a_.imshow(im, cmap="magma", vmin=0, vmax=0.15)
                else:
                    a_.imshow(im, cmap="RdBu", vmin=-0.5, vmax=0.5)
                a_.set_xticks([]); a_.set_yticks([])
                if fila == 0:
                    a_.set_title(cols[j], fontsize=10)
            ax[fila, 0].set_ylabel(f"{nom}\n{['NDVI', 'NBR'][c]}\n{FECHAS_T[a]} → {FECHAS_T[b]}", fontsize=8.5)
    fig.suptitle("D1: futuros sanos generados por difusión condicional desde la fecha previa (sin ver la posterior)")
    fig.tight_layout()
    os.makedirs(os.path.join("post", "figs"), exist_ok=True)
    fig.savefig(os.path.join("post", "figs", "D1_contrafactuales.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


DIF_D1, J_D1 = entrenar_d1()                                  # MODO "lib": solo definiciones + modelo (lo usa D2)
if MODO in ("evaluar", "todo"):
    PASOS_D1 = evaluar_d1(DIF_D1)
    figura_d1(DIF_D1, PASOS_D1)
    print("Figura: post/figs/D1_contrafactuales.png")
