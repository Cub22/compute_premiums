import numpy as np
from scipy.integrate import solve_ivp, simpson

# ============================================================
# Parameters from Table 5.2 (SVEI3RD) and Table 5.3 (SVEIRD)
# ============================================================
N = 5_430_000  # Mazowsze population

params_d1 = dict(beta=1.0523, alpha=0.1187, sigma=0.4875, gamma=0.0074,
                 p1=0.1716, p2=0.2873, delta=0.3720, mu=0.0007, R0=2.99)
params_d2 = dict(beta=0.6841, alpha=0.0963, sigma=0.0463, gamma=0.0815,
                 p1=0.0183, p2=0.2140, delta=0.3287, mu=0.0006, R0=1.73)

# Insurance assumptions
delta_f = 0.03 / 365  # daily force of interest (~3% annual)
c1, c2, c3 = 0.2, 1.0, 3.0  # benefit rates per infected-day
b_d = 50.0  # lump-sum death benefit

T = 365  # horizon in days

def svei3rd_ode(t, y, p):
    S, V, E, I1, I2, I3, R, D = y
    I_total = I1 + I2 + I3
    dS = -p['beta']*S*I_total/N - p['alpha']*S
    dV = p['alpha']*S - p['sigma']*p['beta']*V*I_total/N
    dE = p['beta']*S*I_total/N + p['sigma']*p['beta']*V*I_total/N - p['gamma']*E
    dI1 = p['gamma']*E - p['p1']*I1
    dI2 = p['p1']*I1 - p['p2']*I2
    dI3 = p['p2']*I2 - p['delta']*I3 - p['mu']*I3
    dR = p['delta']*I3
    dD = p['mu']*I3
    return [dS, dV, dE, dI1, dI2, dI3, dR, dD]

def initial_conditions(p):
    """Approximate initial conditions for Mazowsze at start of analysis window."""
    # ~50% vaccinated, small infected seed
    V0 = 0.50 * N
    I1_0 = 500.0
    I2_0 = 50.0
    I3_0 = 10.0
    E0 = 200.0
    R0_init = 0.05 * N
    D0 = 1000.0
    S0 = N - V0 - E0 - I1_0 - I2_0 - I3_0 - R0_init - D0
    return [S0, V0, E0, I1_0, I2_0, I3_0, R0_init, D0]

def compute_apv(p, label):
    y0 = initial_conditions(p)
    t_span = (0, T)
    t_eval = np.linspace(0, T, T+1)
    
    sol = solve_ivp(svei3rd_ode, t_span, y0, args=(p,), t_eval=t_eval,
                    method='RK45', max_step=1.0, rtol=1e-9, atol=1e-9)
    
    t = sol.t
    S, V, E, I1, I2, I3, R, D = sol.y
    
    discount = np.exp(-delta_f * t)
    
    # APV of premiums (S + V pay premiums)
    a_prem = simpson(discount * (S + V), x=t)
    
    # APV of benefits for each stage
    a_i1 = simpson(discount * I1, x=t)
    a_i2 = simpson(discount * I2, x=t)
    a_i3 = simpson(discount * I3, x=t)
    a_i_total = a_i1 + a_i2 + a_i3
    
    # APV of death benefits: mu * integral of discounted I3
    A_d = b_d * p['mu'] * a_i3
    
    # APV of weighted benefits
    a_ben = c1 * a_i1 + c2 * a_i2 + c3 * a_i3
    
    # Net premium (SVEI3RD)
    P_svei3rd = (a_ben + A_d) / a_prem
    
    # SIR-equivalent premium (all infected treated equally, rate=1)
    P_sir_equiv = a_i_total / a_prem
    
    # Reserve function V(pi, t) for SVEI3RD with pi = P_svei3rd
    cum_prem = np.cumsum(np.concatenate([[0], 
        0.5*(((S[:-1]+V[:-1]) + (S[1:]+V[1:]))) * np.diff(t)])) * P_svei3rd
    cum_ben = np.cumsum(np.concatenate([[0],
        0.5*((c1*(I1[:-1]+I1[1:]) + c2*(I2[:-1]+I2[1:]) + c3*(I3[:-1]+I3[1:]))) * np.diff(t)]))
    cum_death = np.cumsum(np.concatenate([[0],
        0.5*(b_d*p['mu']*(I3[:-1]+I3[1:])) * np.diff(t)]))
    reserve = cum_prem - cum_ben - cum_death
    
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  R0 = {p['R0']}")
    print(f"  Horyzont T = {T} dni, delta_f = {delta_f*365:.4f}/rok")
    print(f"")
    print(f"  APV składek (a_prem_T):       {a_prem:>16,.2f} osobodni")
    print(f"  APV I1 (a^i1_T):              {a_i1:>16,.2f} osobodni")
    print(f"  APV I2 (a^i2_T):              {a_i2:>16,.2f} osobodni")
    print(f"  APV I3 (a^i3_T):              {a_i3:>16,.2f} osobodni")
    print(f"  APV I łącznie (a^i_T):        {a_i_total:>16,.2f} osobodni")
    print(f"")
    print(f"  APV świadczeń ciągłych:       {a_ben:>16,.2f}")
    print(f"    w tym: c1*a^i1 =            {c1*a_i1:>16,.2f}")
    print(f"    w tym: c2*a^i2 =            {c2*a_i2:>16,.2f}")
    print(f"    w tym: c3*a^i3 =            {c3*a_i3:>16,.2f}")
    print(f"  APV świadczeń śmierci (A^d):  {A_d:>16,.2f}")
    print(f"  APV świadczeń łącznie:        {a_ben+A_d:>16,.2f}")
    print(f"")
    print(f"  Składka netto SVEI3RD (P):    {P_svei3rd:>16.6f} j.p./osobę/dzień")
    print(f"  Składka netto SIR-equiv:      {P_sir_equiv:>16.6f} j.p./osobę/dzień")
    print(f"")
    print(f"  Rezerwa V(P,t) — wybrane wartości:")
    for day in [0, 30, 60, 90, 120, 180, 270, 365]:
        if day <= T:
            print(f"    t={day:>3d} dni:  V = {reserve[day]:>14,.2f}")
    
    # Check reserve shape
    peak_idx = np.argmax(reserve)
    min_idx = np.argmin(reserve)
    print(f"")
    print(f"  Maksimum rezerwy:  V = {reserve[peak_idx]:>14,.2f}  w dniu t = {t[peak_idx]:.0f}")
    if reserve[min_idx] < 0:
        print(f"  Minimum rezerwy:   V = {reserve[min_idx]:>14,.2f}  w dniu t = {t[min_idx]:.0f}")
    print(f"  Rezerwa końcowa:   V = {reserve[-1]:>14,.2f}")
    
    # Determine shape classification
    # Check 1/R0 - 1
    inv_R0 = 1/p['R0'] - 1
    print(f"")
    print(f"  Klasyfikacja kształtu rezerwy (Tabela 2.1):")
    print(f"    1/R0 - 1 = {inv_R0:.4f}")
    print(f"    Składka netto P = {P_svei3rd:.6f}")
    if inv_R0 < 0:
        print(f"    Ponieważ R0 > 1, mamy 1/R0 - 1 < 0 < P,")
        print(f"    więc P należy do przedziału (1/R0-1, ...)")
    
    return dict(a_prem=a_prem, a_i1=a_i1, a_i2=a_i2, a_i3=a_i3,
                a_ben=a_ben, A_d=A_d, P=P_svei3rd, P_sir=P_sir_equiv,
                reserve=reserve, t=t, S=S, V=V, I1=I1, I2=I2, I3=I3)


res_d1 = compute_apv(params_d1, "DAWKA 1 (29/08/2021 – 04/10/2021)")
res_d2 = compute_apv(params_d2, "DAWKA 2 (16/10/2021 – 30/11/2021)")

# Summary comparison table
print(f"\n\n{'='*70}")
print(f"  TABELA PORÓWNAWCZA — Składki netto SVEI3RD")
print(f"{'='*70}")
print(f"  {'Wielkość':<35s} {'Dawka 1':>14s} {'Dawka 2':>14s}")
print(f"  {'-'*63}")
print(f"  {'a^prem_T (osobodni)':<35s} {res_d1['a_prem']:>14,.0f} {res_d2['a_prem']:>14,.0f}")
print(f"  {'a^i1_T (osobodni)':<35s} {res_d1['a_i1']:>14,.0f} {res_d2['a_i1']:>14,.0f}")
print(f"  {'a^i2_T (osobodni)':<35s} {res_d1['a_i2']:>14,.0f} {res_d2['a_i2']:>14,.0f}")
print(f"  {'a^i3_T (osobodni)':<35s} {res_d1['a_i3']:>14,.0f} {res_d2['a_i3']:>14,.0f}")
print(f"  {'APV świadczeń ciągłych':<35s} {res_d1['a_ben']:>14,.0f} {res_d2['a_ben']:>14,.0f}")
print(f"  {'APV śmierci (A^d)':<35s} {res_d1['A_d']:>14,.2f} {res_d2['A_d']:>14,.2f}")
print(f"  {'P_SVEI3RD (j.p./os./dzień)':<35s} {res_d1['P']:>14.6f} {res_d2['P']:>14.6f}")
print(f"  {'P_SIR-equiv (j.p./os./dzień)':<35s} {res_d1['P_sir']:>14.6f} {res_d2['P_sir']:>14.6f}")
print(f"  {'Stosunek P_D2/P_D1':<35s} {res_d2['P']/res_d1['P']:>14.4f}")

# Generate reserve plot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, res, label, pars in [
    (axes[0], res_d1, "Dawka 1 ($R_0 = 2{,}99$)", params_d1),
    (axes[1], res_d2, "Dawka 2 ($R_0 = 1{,}73$)", params_d2)]:
    t = res['t']
    r = res['reserve'] / 1e6
    ax.plot(t, r, 'b-', linewidth=2)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    peak_idx = np.argmax(res['reserve'])
    ax.plot(t[peak_idx], r[peak_idx], 'ro', markersize=8)
    ax.annotate(f"max = {r[peak_idx]:.1f} mln\n(t = {t[peak_idx]:.0f})",
                xy=(t[peak_idx], r[peak_idx]), xytext=(t[peak_idx]+30, r[peak_idx]*0.85),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='red'))
    ax.set_xlabel("Czas (dni)", fontsize=11)
    ax.set_ylabel("Rezerwa $V(\\bar{P}, t)$ [mln j.p.]", fontsize=11)
    ax.set_title(label, fontsize=12)
    ax.grid(True, alpha=0.3)

fig.suptitle("Funkcja rezerwy ubezpieczyciela — model SVEI3RD, województwo mazowieckie",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/reserve_plot.png', dpi=150, bbox_inches='tight')
print("\nPlot saved.")