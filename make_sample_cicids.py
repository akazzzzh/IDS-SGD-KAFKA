import pandas as pd
import numpy as np, os
os.makedirs('data', exist_ok=True)
n=500
rng=np.random.RandomState(42)
df=pd.DataFrame({
 'src_ip': rng.choice(['10.0.0.1','10.0.0.2','10.0.0.3','192.168.0.5'], size=n),
 'dst_ip': rng.choice(['8.8.8.8','1.1.1.1','10.0.0.4'], size=n),
 'src_port': rng.randint(1024,65535,size=n),
 'dst_port': rng.choice([80,443,22,53,8080], size=n),
 'protocol': rng.choice(['TCP','UDP','ICMP'], size=n, p=[0.7,0.25,0.05]),
 'duration': rng.exponential(scale=0.5, size=n),
 'total_bytes': rng.randint(40,20000,size=n),
 'total_packets': rng.randint(1,200,size=n),
 'tcp_flags': rng.choice(['S','A','PA','F','R',''], size=n),
})
df['avg_pkt_size']=df['total_bytes']/df['total_packets']
df['label']='normal'
dos_idx=rng.choice(n, size=50, replace=False)
df.loc[dos_idx,'label']='dos'
probe_idx=rng.choice(list(set(range(n))-set(dos_idx)), size=30, replace=False)
df.loc[probe_idx,'label']='probe'
df=df.sample(frac=1, random_state=1).reset_index(drop=True)
outp='data/sample_cicids_small.csv'
df.to_csv(outp, index=False)
print('Wrote', outp)
