import sys
import numpy as _np
# non-linear harvester (M=24 mW, a=150, b=0.014)
M_, a_, b_ = 0.024, 150.0, 0.014
E_MIN_DC = float(sys.argv[1])*1e-3
Om = 1/(1+_np.exp(a_*b_))
y_ = E_MIN_DC*(1-Om) + M_*Om
P_RF = b_ - _np.log(M_/y_ - 1)/a_
print(f"DC target={E_MIN_DC*1e3:.0f} mW -> RF threshold={P_RF*1e3:.2f} mW")
import numpy as np
r = np.random.default_rng(7)
Na, Ku, Pt, E_req = 8, 4, 10, P_RF*0.5
BETA_, ETA_ = 1e-3, 0.5

def crand(s): return (r.standard_normal(s) + 1j*r.standard_normal(s))/np.sqrt(2)

def make(S, M=8):                        # proti user/device er alada speed
    U = Ku + 1
    fds = r.uniform(0.02, 0.3, (S, U))
    g = crand((S, U, M))/np.sqrt(M)
    th = r.uniform(-np.pi/2, np.pi/2, (S, U, M)); al = r.uniform(0, 2*np.pi, (S, U, M))
    a = np.exp(1j*np.pi*np.sin(th)[..., None]*np.arange(Na))
    ph = np.exp(1j*2*np.pi*(fds[..., None]*np.cos(al))[..., None]*np.arange(6))
    h = np.einsum('skm,skmn,skmt->stkn', g, a, ph, optimize=True)
    past = h[:, :5] + 0.1*crand((S, 5, U, Na))
    return past, h[:, 5], fds

tr_x, tr_y, _ = make(20000)
w = np.linalg.lstsq(tr_x.transpose(0,2,3,1).reshape(-1,5), tr_y.reshape(-1), rcond=None)[0]

def run(S=20000):
    x, h, fds = make(S)
    p = np.einsum('stkn,t->skn', x, w)               # common predictor
    W = np.linalg.pinv(p[:, :Ku]); W /= np.linalg.norm(W, axis=1, keepdims=True)
    gp = p[:, Ku]; v = gp.conj()/np.linalg.norm(gp, axis=1, keepdims=True)
    G = np.abs(h[:, :Ku] @ W)**2*Pt/Ku
    I_e = np.abs(np.einsum('skn,sn->sk', h[:, :Ku], v))**2*Pt
    ge = h[:, Ku]
    leak = (np.abs(np.einsum('sn,snk->sk', ge, W))**2).sum(1)*Pt/Ku
    beam = np.abs((ge*v).sum(1))**2*Pt
    base = E_req*Pt*0 + (np.abs(gp)**2).sum(1)*ETA_*BETA_*Pt/E_req
    need = (E_req/(ETA_*BETA_) - leak)/np.where(beam > leak, beam - leak, 1e-12)
    need = np.where(leak >= E_req/(ETA_*BETA_), 0, need)
    m_req = np.where(need <= 0.9, np.clip(need, 0, None)*base, 1e9)
    return G, I_e, base, m_req, fds[:, Ku]

def rate(G, I_e, rho):
    Gs = G*(1-rho)[:, None, None]
    S_ = np.diagonal(Gs, axis1=1, axis2=2)
    return np.log2(1 + S_/(Gs.sum(2) - S_ + I_e*rho[:, None] + 1)).sum(1)

cal = run(); te = run()
edges = np.linspace(0.02, 0.3, 8)
bin_of = lambda f: np.clip(np.digitize(f, edges)-1, 0, 6)
for target in [0.8, 0.9]:
    mA = np.quantile(cal[3], target, method='lower')
    mC = np.array([np.quantile(cal[3][bin_of(cal[4]) == b], target, method='lower') for b in range(7)])
    G, I_e, base, m_req, fd_e = te
    for name, m in [("A same margin", np.full(len(base), mA)), ("C speed known", mC[bin_of(fd_e)])]:
        rho = np.clip(m/base, 0, 0.9)
        met = (m >= m_req) | (rho >= 0.9)*(m_req < 1e9)
        print(f"target={target:.0%} {name}: rate={rate(G, I_e, rho).mean():.3f}, met={100*met.mean():.1f}%")

# ---- B: itihash theke margin shekha (chhoto MLP, quantile loss) ----
def feats(S):
    x, h, fds = make(S)
    p = np.einsum('stkn,t->skn', x, w)
    W = np.linalg.pinv(p[:, :Ku]); W /= np.linalg.norm(W, axis=1, keepdims=True)
    gp = p[:, Ku]; v = gp.conj()/np.linalg.norm(gp, axis=1, keepdims=True)
    G = np.abs(h[:, :Ku] @ W)**2*Pt/Ku
    I_e = np.abs(np.einsum('skn,sn->sk', h[:, :Ku], v))**2*Pt
    ge = h[:, Ku]
    leak = (np.abs(np.einsum('sn,snk->sk', ge, W))**2).sum(1)*Pt/Ku
    beam = np.abs((ge*v).sum(1))**2*Pt
    base = (np.abs(gp)**2).sum(1)*ETA_*BETA_*Pt/E_req
    need = (E_req/(ETA_*BETA_) - leak)/np.where(beam > leak, beam - leak, 1e-12)
    need = np.where(leak >= E_req/(ETA_*BETA_), 0, need)
    m_req = np.where(need <= 0.9, np.clip(need, 0, None)*base, 1e9)
    # input: shudhu ja tower jane (itihash), ashol channel ba speed na
    e = x[:, :, Ku]                                          # [S,5,N]
    corr = np.einsum('san,sbn->sab', e.conj(), e)/Na
    lk = (np.abs(np.einsum('sn,snk->sk', gp, W))**2).sum(1)
    X = np.concatenate([corr.real.reshape(S, -1), corr.imag.reshape(S, -1),
                        np.log(base)[:, None], lk[:, None]], 1)
    return X, (G, I_e, base, m_req, fds[:, Ku])

Xtr, tr = feats(100000)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
Xtr = (Xtr - mu)/sd
y = np.log(np.clip(tr[3], 1e-2, 50))
Xc, cal2 = feats(20000); Xe, te2 = feats(20000)
Xc, Xe = (Xc - mu)/sd, (Xe - mu)/sd

def mlp(X, P_):
    a1 = np.maximum(X @ P_[0] + P_[1], 0); a2 = np.maximum(a1 @ P_[2] + P_[3], 0)
    return a1, a2, (a2 @ P_[4] + P_[5])[:, 0]

for target in [0.8, 0.9]:
    d = [Xtr.shape[1], 64, 64, 1]
    P_ = []
    for i in range(3):
        P_ += [r.standard_normal((d[i], d[i+1]))*np.sqrt(2/d[i])*(0.1 if i == 2 else 1), np.zeros(d[i+1])]
    M1 = [np.zeros_like(q) for q in P_]; M2 = [np.zeros_like(q) for q in P_]
    for step in range(1, 6001):
        idx = r.integers(0, len(y), 256); X = Xtr[idx]
        a1, a2, out = mlp(X, P_)
        dout = np.where(y[idx] > out, -target, 1 - target)[:, None]/256   # pinball loss
        g5, g6 = a2.T @ dout, dout.sum(0)
        d2 = (dout @ P_[4].T)*(a2 > 0); g3, g4 = a1.T @ d2, d2.sum(0)
        d1 = (d2 @ P_[2].T)*(a1 > 0); g1, g2 = X.T @ d1, d1.sum(0)
        lr = 3e-3 if step < 4000 else 5e-4
        for i, gr in enumerate([g1, g2, g3, g4, g5, g6]):
            M1[i] = 0.9*M1[i] + 0.1*gr; M2[i] = 0.999*M2[i] + 0.001*gr**2
            P_[i] -= lr*(M1[i]/(1-0.9**step))/(np.sqrt(M2[i]/(1-0.999**step)) + 1e-8)
    # calibration: target thik rakhar jonno ekta offset
    off = np.quantile(np.log(np.clip(cal2[3], 1e-2, 1e9)) - mlp(Xc, P_)[2], target)
    G, I_e, base, m_req, _ = te2
    rho = np.clip(np.exp(mlp(Xe, P_)[2] + off)/base, 0, 0.9)
    met = (rho*base >= m_req) | ((rho >= 0.9) & (m_req < 1e9))
    print(f"target={target:.0%} B learned: rate={rate(G, I_e, rho).mean():.3f}, met={100*met.mean():.1f}%")

# ---- D: sobar eki fixed rho ----
for target in [0.8, 0.9]:
    need_c = np.where(cal2[3] < 1e9, cal2[3]/cal2[2], 1e9)
    rr = min(np.quantile(need_c, target, method='lower'), 0.9)
    G, I_e, base, m_req, _ = te2
    rho = np.full(len(base), rr)
    met = (rho*base >= m_req) | ((rho >= 0.9) & (m_req < 1e9))
    print(f"target={target:.0%} D fixed rho={rr:.3f}: rate={rate(G, I_e, rho).mean():.3f}, met={100*met.mean():.1f}%")

# F: DA-MD dhoroner baseline: sobar jonno eki error variance, MC sampling, itihash nei
def block(S):
    x, h, fds = make(S)
    p = np.einsum('stkn,t->skn', x, w)
    return p, h
def setup(p, h):
    W = np.linalg.pinv(p[:, :Ku]); W /= np.linalg.norm(W, axis=1, keepdims=True)
    gp = p[:, Ku]; v = gp.conj()/np.linalg.norm(gp, axis=1, keepdims=True)
    return W, gp, v
def need_rho(g, W, v):
    leak = (np.abs(np.einsum('sn,snk->sk', g, W))**2).sum(1)*Pt/Ku
    beam = np.abs((g*v).sum(1))**2*Pt
    req = E_req/(ETA_*BETA_)
    n = (req - leak)/np.where(beam > leak, beam-leak, 1e-12)
    return np.where(leak >= req, 0, np.clip(n, 0, 1e9))
cp, ch = block(20000); tp, th_ = block(20000)
var = np.mean(np.abs(ch[:, Ku] - cp[:, Ku])**2)
def mc_needs(p, L=200):
    W, gp, v = setup(p, None)
    return np.stack([need_rho(gp + np.sqrt(var)*crand(gp.shape), W, v) for _ in range(L)], 1)
def score(p, h, rho):
    W, gp, v = setup(p, None)
    G = np.abs(h[:, :Ku] @ W)**2*Pt/Ku
    I_e = np.abs(np.einsum('skn,sn->sk', h[:, :Ku], v))**2*Pt
    met = (rho >= need_rho(h[:, Ku], W, v)) 
    return rate(G, I_e, rho).mean(), met.mean()
cn_, tn_ = mc_needs(cp), mc_needs(tp)
for target in [0.8, 0.9]:
    lo, hi = 0.3, 0.999
    for _ in range(14):
        q = (lo+hi)/2
        r_ = np.clip(np.quantile(cn_, q, axis=1), 0, 0.9)
        if score(cp, ch, r_)[1] < target: lo = q
        else: hi = q
    res = score(tp, th_, np.clip(np.quantile(tn_, hi, axis=1), 0, 0.9))
    print(f"target={target:.0%} F fixed-variance MC: rate={res[0]:.3f}, met={100*res[1]:.1f}% (var={var:.3f})")
