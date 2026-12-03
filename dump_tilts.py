import argparse, os
parser = argparse.ArgumentParser()
parser.add_argument("hkdb")
parser.add_argument("odir")
parser.add_argument(      "--root",  type=str,   default=None)
parser.add_argument(      "--t1",    type=float, default=None)
parser.add_argument(      "--t2",    type=float, default=None)
parser.add_argument(      "--dt",    type=float, default=1.0)
parser.add_argument(      "--bsize", type=float, default=100000)
parser.add_argument("-c", "--cont",  action="store_true")
parser.add_argument("-F", "--finish",action="store_true", help="Whether to output potentially incomplete files")
args = parser.parse_args()
import numpy as np, warnings, yaml, contextlib
from pixell import bunch, utils, mpi, sqlite
import fast_g3

def read_yaml(fname):
	with open(fname, "r") as ifile:
		return yaml.safe_load(ifile)

def find_hk_root():
	y = read_yaml(os.environ["SOTODLIB_SITECONFIG"])
	so_root = y["tags"]["so_root"]
	data_root = y["obsfiledb.prefix"].format(so_root=so_root)
	hk_root = os.path.join(data_root, "lat", "hk")
	return hk_root

def calc_dt(t):
	if len(t) < 2: raise ValueError("Need at least 2 samples to estimate dt")
	return (t[-1]-t[0])/(len(t)-1)

def jumpsplit(t, tol=10):
	steps = np.diff(t)
	dt    = np.median(steps[::100])
	jumps = np.where(steps > dt*tol)[0]+1
	jumps = np.concatenate([[0],jumps,[len(t)]])
	return jumps

class Resampler:
	"""Feed in data at one sample rate, and get out data resampled to
	a specific lower sampling, specified by dt and t0"""
	def __init__(self, t0=0.0, dt=1.0, tol=1e-3, debug=False):
		self.t0    = t0
		self.dt    = dt
		self.tol   = tol
		self.debug = debug
		self.iseg  = 0
		self.isub  = 0
		self.wbuf  = None
		self.ibuf  = None
		self.tprev = None
		self.obuf  = []
	def push(self, t, d):
		jumps = jumpsplit(t)
		for ji in range(len(jumps)-1):
			i1 = jumps[ji]
			i2 = jumps[ji+1]
			self._push(t[i1:i2], d[...,i1:i2])
	def _push(self, t, d):
		# Ignore ultra-short, segments where we can't estimate the sample rate
		if len(t) < 2: return
		idt   = calc_dt(t)
		bsize = max(1,utils.ceil(self.dt/idt))
		if self.ibuf is None:
			self.ibuf  = bunch.Bunch(t=t, d=d, dt=idt, bsize=bsize)
		else:
			# Was there a data jump?
			Δt = t[0]-self.tprev
			if np.abs(Δt-idt) > self.tol*idt:
				# New segment. Process what remains of the old one fisrst
				self._process(finish=True)
				# Then start a new one
				self.ibuf = bunch.Bunch(t=t, d=d, dt=idt, bsize=bsize)
			else:
				# More data for current segment
				self.ibuf.t = np.concatenate([self.ibuf.t, t], axis=-1)
				self.ibuf.d = np.concatenate([self.ibuf.d, d], axis=-1)
		self.tprev = t[-1]
	def pop(self, finish=False):
		self._process(finish=finish)
		if self.obuf: return self.obuf.pop(0)
	def _process(self, finish=False):
		if self.ibuf is not None and len(self.ibuf.t) > 0:
			# 1. Dowsample all whole work-samples in buffer
			if self.ibuf.bsize != 1:
				if self.debug and len(self.ibuf.t) > 1:
					dt = calc_dt(self.ibuf.t)
					if np.abs(dt/self.ibuf.dt-1) > self.tol:
						warnings.warn("Inconsistent step size in Resampler. %e vs %e %d. Skip" % (dt, self.ibuf.dt, len(self.ibuf.t)))
						return self._next_seg()
				bd = utils.blockify(self.ibuf.d, self.ibuf.bsize)
				nb = bd.shape[-2]
				if nb == 0:
					if finish: self._next_seg()
					return None # not enough data yet
				wd = utils.medmean(bd, axis=-1)
				wt = self.ibuf.t[0::self.ibuf.bsize][:wd.shape[-1]]
				# Assign time to middle of downsampled sample
				wt += (self.dt-self.ibuf.dt)/2
				if self.debug and len(wt) > 1:
					odt = calc_dt(wt)
					if odt < self.dt/3:
						raise ValueError("Undersampling in Resampler")
			else:
				wd = self.ibuf.d
				wt = self.ibuf.t
				nb = len(wt)
			# 2. Consume from input buffer
			if self.wbuf is None:
				self.wbuf = bunch.Bunch(t=wt, d=wd)
			else:
				self.wbuf.t = np.concatenate([self.wbuf.t, wt], axis=-1)
				self.wbuf.d = np.concatenate([self.wbuf.d, wd], axis=-1)
			self.ibuf.t = self.ibuf.t[    nb*self.ibuf.bsize:]
			self.ibuf.d = self.ibuf.d[...,nb*self.ibuf.bsize:]
		# If we got here and there is no wbuf, then there is nothing to do
		if self.wbuf is None or len(self.wbuf.t) < 3:
			if finish: self._next_seg()
			return
		# 3. Interpolate, taking into account that we need a sample of context
		wt = self.wbuf.t
		wd = self.wbuf.d
		if self.debug:
			steps  = np.diff(wt)
			med_dt = np.median(steps)
			max_dt = np.max(steps)
			if max_dt > med_dt * 10:
				raise ValueError("Interpolating over gap in Resampler")
		i1 = utils.ceil((wt[ 0]-self.t0)/self.dt)
		i2 = utils.ceil((wt[-1]-self.t0)/self.dt)-1 # exclusive end
		ot = np.arange(i1,i2)*self.dt
		od = utils.interp(ot, wt, wd)
		# 3. Build an output chunk
		chunk = bunch.Bunch(t=ot, d=od, iseg=self.iseg, isub=self.isub)
		# 4. Update our internal state
		if finish:
			self._next_seg()
		else:
			nused = i2-i1 # Not +1 because last element will become first in next chunk
			self.wbuf = bunch.Bunch(t=self.wbuf.t[nused:], d=self.wbuf.d[...,nused:])
			self.isub += 1
		self.obuf.append(chunk)
	def _next_seg(self):
		# Give up on the rest of the data in the pipeline
		self.ibuf = None
		self.wbuf = None
		self.iseg += 1
		self.isub = 0

# This seems to be valid only for ASO
tiltmeter_mappings = {
	"m1_bot": ["lat.env-labjack-inclinometer-m1.feeds.sensors",  "AIN76V", "AIN78V", "AIN82V" , "AIN84V" , "AIN80V" ,-0.0506, -0.0511],
	"m1_top": ["lat.env-labjack-inclinometer-m1.feeds.sensors",  "AIN73V", "AIN75V", "AIN79V" , "AIN81V" , "AIN77V" , 0.05  , -0.05  ],
	"m2_bot": ["lat.env-labjack-inclinometer-m1.feeds.sensors",  "AIN49V", "AIN51V", "AIN55V" , "AIN57V" , "AIN53V" , 0.05  ,  0.05  ],
	"m2_top": ["lat.env-labjack-inclinometer-m1.feeds.sensors",  "AIN52V", "AIN54V", "AIN58V" , "AIN60V" , "AIN56V" , 0.05  ,  0.05  ],
	"yokeb":  ["lat.env-labjack-inclinometer-m1.feeds.sensors",  "AIN97V", "AIN99V", "AIN103V", "AIN105V", "AIN101V", 0.05  ,  0.05  ],
	"is1":    ["lat.env-labjack-inclinometer-is1.feeds.sensors", "AIN0V" , "AIN1V" , "AIN2V"  , "AIN3V"  , "AIN4V"  , 0.0520, -0.0511],
}

def read_tiltmeters(g3file, mappings=tiltmeter_mappings):
	"""Reads and calibrates tiltmeters from the file. Missing ones as skipped, and
	will not be present in the output dict"""
	groups   = {}
	tiltdata = {}
	for tiltname, mapping in mappings.items():
		# Read in the sensor-group's data if we haven't yet
		gname = mapping[0]
		if gname not in groups:
			try: gdata = g3file.read_tsmap(gname)
			except KeyError: gdata = None
			groups[gname] = gdata
		gdata = groups[gname]
		if gdata is None: continue
		# Get our actual sensors, if available
		snames = mapping[1:6]
		sdata  = [gdata[sname] for sname in snames if sname in gdata]
		# Skip if any was missing
		if len(sdata) != len(snames): continue
		# Calibrate, producing the final feeds
		xcorr, ycorr = mapping[6:]
		ctime = gdata["times"]
		x     = (sdata[0]-sdata[1])*(xcorr*3600)
		y     = (sdata[2]-sdata[3])*(ycorr*3600)
		T     = sdata[4]
		tiltdata[tiltname] = {"ctime": ctime, "data":np.array([x,y,T])}
	return tiltdata

def read_boresight(g3file):
	gdata = g3file.read_tsmap(["lat.acu.feeds.acu_udp_stream/ACU_broadcast/Corrected_Azimuth", "lat.acu.feeds.acu_udp_stream/ACU_broadcast/Corrected_Elevation"])
	return {"ctime": gdata["times"], "data": np.array([gdata["Corrected_Azimuth"], gdata["Corrected_Elevation"]])}

def read_yaml(fname):
	with open(fname, "r") as ifile:
		return yaml.safe_load(ifile)

@contextlib.contextmanager
def open_hk(dbfile):
	if dbfile.endswith(".db") or dbfile.endswith(".sqlite"):
		with sqlite.open(dbfile, "ro") as f:
			yield f
	elif dbfile.endswith(".cfg"):
		cfg = read_yaml(dbfile)
		u   = cfg["db_url"]
		import psycopg
		with psycopg.connect(dbname=u["database"], user=u["username"], password=u["password"], host="storage2") as f:
			yield f

# We use a hardcoded t0 instead of a more complicated query because hkdb queries involving
# hk_frames are quite slow
def get_sens_files(hkdb, root="", t0=1776500000):
	fnames = []
	ranges = []
	with open_hk(hkdb) as db:
		for fname, t1, t2 in db.execute("select path, start_time, end_time from hk_files order by start_time"):
			if isinstance(fname, bytes): fname = fname.decode()
			fname = os.path.join(root, fname)
			fnames.append(fname)
			ranges.append((t1,t2))
	fnames = np.array(fnames)
	ranges = np.array(ranges, dtype=float).reshape(-1,2)
	if t0 is not None:
		good = ranges[:,0] >= t0
		fnames, ranges = fnames[good], ranges[good]
	return bunch.Bunch(fnames=fnames, ranges=ranges)

chunk_dtype = [("cid","i"),("t1","d"),("t2","d")]
def find_chunks(hkinfo, bsize=100000):
	"""Return which chunks contain files in hkinfo"""
	cids   = np.unique(utils.floor(hkinfo.ranges/bsize).reshape(-1))
	chunks = np.zeros(len(cids), chunk_dtype).view(np.recarray)
	chunks.cid  = cids
	chunks.t1   = cids*bsize
	chunks.t2   = chunks.t1+bsize
	return chunks

def make_oname(odir, t1): return os.path.join(odir, "tilt_%10.0f.hdf"   % t1)
def make_ename(odir, t1): return os.path.join(odir, "tilt_%10.0f.empty" % t1)
def skip_done(chunks, odir):
	done = [os.path.isfile(make_oname(odir, t1)) or os.path.isfile(make_ename(odir, t1)) for t1 in chunks.t1]
	done = np.array(done)
	return chunks[~done]

def range_overlap(r1, r2):
	i1 = max(r1[0], r2[0])
	i2 = min(r1[1], r2[1])
	return i1, i2

def mask2bins(mask):
	return np.where(np.diff(np.concatenate([[False],mask,[False]])))[0].reshape(-1,2)

def deglitch_bore(bore, width=5):
	# Inefficient implementation, but there should be very few gaps in the first place
	bore = bore.copy()
	for b in bore:
		bins = mask2bins(b==0)
		for i1, i2 in bins:
			if   i2-i1 > width: continue
			if   i1 == 0 and i2 == len(b): continue
			if   i1 == 0:      ref = b[i2]
			elif i2 == len(b): ref = b[i1-1]
			else: ref = 0.5*(b[i1-1]+b[i2])
			b[i1:i2] = ref
	return bore

def build_turn_mask(az, tol=1000):
	accel = np.abs(np.gradient(np.gradient(az)))
	ref   = np.median(accel[::10])
	mask  = accel > ref*tol
	return mask

def adjust_mask(mask, delay=2.0, extend=8.0, dt=1.0):
	idel = utils.nint(delay/dt)
	iext = utils.nint(extend/dt)
	bins  = mask2bins(mask)
	omask = np.zeros_like(mask)
	for i1,i2 in bins:
		omask[i1+idel:i2+iext] = True
	return omask

# Alternative chunk-centric approach. Reads a single chunk
class Reader:
	def __init__(self, hkinfo, fields=None, dt=1.0, dtype=np.float32, verbose=True):
		self.mappings = tiltmeter_mappings
		self.fields   = fields or sorted(list(self.mappings.keys()))
		self.dt       = dt
		self.nfield   = len(self.fields)
		self.hkinfo   = hkinfo
		self.dtype    = dtype
		self.verbose  = verbose
	def range_files(self, t1, t2):
		i1 = np.searchsorted(self.hkinfo.ranges[:,1], t1)
		i2 = np.searchsorted(self.hkinfo.ranges[:,0], t2)
		return self.hkinfo.fnames[i1:i2]
	def read(self, t1, t2):
		ifiles = self.range_files(t1, t2)
		si1    = utils.nint(t1/self.dt)
		si2    = utils.nint(t2/self.dt)
		nsamp  = si2-si1+1
		data   = np.zeros((self.nfield, 3, nsamp), dtype=self.dtype)
		ctime  = (np.arange(nsamp)+si1)*self.dt
		nhit   = np.zeros((self.nfield, nsamp), np.int16)
		resamplers = [Resampler(dt=self.dt) for field in self.fields]
		# Boresight stuff
		bore_data  = np.zeros((2,nsamp), dtype=self.dtype)
		bore_resamp= Resampler(dt=self.dt)
		bore_nhit  = np.zeros(nsamp, np.int16)
		for i, ifile in enumerate(ifiles):
			try:
				with fast_g3.open(ifile) as g3file:
					tiltdata = read_tiltmeters(g3file)
					bore_raw = read_boresight (g3file)
					if self.verbose: print("%4d Read %s %s" % (comm.rank, ifile, ",".join(sorted(list(tiltdata.keys())))))
					for ifield, name in enumerate(self.fields):
						if name not in tiltdata: continue
						val = tiltdata[name]
						resamplers[ifield].push(t=val["ctime"], d=val["data"])
						self._read_helper((si1,si2), resamplers[ifield], data[ifield], nhit[ifield])
					bore_resamp.push(t=bore_raw["ctime"], d=bore_raw["data"])
					self._read_helper((si1,si2), bore_resamp, bore_data, bore_nhit)
			except (OSError,KeyError) as e:
				if self.verbose: print("%4d Error reading %s: %s" % (comm.rank, ifile, str(e)))
		# Flush
		for ifield, name in enumerate(self.fields):
			self._read_helper((si1,si2), resamplers[ifield], data[ifield], nhit[ifield], finish=True)
		self._read_helper((si1,si2), bore_resamp, bore_data, bore_nhit, finish=True)
		# Prune to those hit
		fhits = np.sum(nhit,-1)
		good  = fhits > 0
		nhit, data, fields = nhit[good], data[good], np.array(self.fields)[good]
		if nhit.size == 0: return None
		# Prune to exposed sample range
		ntot = np.sum(nhit,0)
		hit  = np.where(ntot>0)[0]
		i1, i2 = hit[0], hit[-1]+1
		ctime, data, nhit, bore_data = [a[...,i1:i2] for a in [ctime, data, nhit, bore_data]]
		bore_data = deglitch_bore(bore_data)
		mask_turn = build_turn_mask(bore_data[0])
		mask_turn = adjust_mask(mask_turn, dt=self.dt)
		mask_hit  = nhit>0
		return bunch.Bunch(ctime=ctime, data=data, bore=bore_data, fields=fields, mask_hit=mask_hit, mask_turn=mask_turn)
	def _read_helper(self, srange, resampler, fdata, nhit, finish=False):
		si1, si2 = srange
		while wbuf := resampler.pop(finish=finish):
			if len(wbuf.t) == 0: continue
			wi1 = utils.nint(wbuf.t[0]/self.dt)
			wi2 = wi1+len(wbuf.t)
			ol1, ol2 = range_overlap((si1, si2), (wi1, wi2))
			if ol2 <= ol1: continue
			fdata[:,ol1-si1:ol2-si1] = wbuf.d[:,ol1-wi1:ol2-wi1]
			nhit[ol1-si1:ol2-si1] += 1

root   = args.root or find_hk_root()
hkinfo = get_sens_files(args.hkdb, root=root)
reader = Reader(hkinfo, dt=args.dt)
chunks = find_chunks(hkinfo, args.bsize)
if not args.finish: chunks = chunks[:-1]
if args.cont: chunks = skip_done(chunks, args.odir)
if args.t1:   chunks = chunks[chunks.t1 >= args.t1]
if args.t2:   chunks = chunks[chunks.t1  < args.t2]
utils.mkdir(args.odir)
comm   =  mpi.COMM_WORLD

for ind in range(comm.rank, len(chunks.cid), comm.size):
	cid    = chunks.cid[ind]
	t1, t2 = chunks.t1[ind], chunks.t2[ind]
	oname  = make_oname(args.odir, t1)
	ename  = make_ename(args.odir, t1)
	# Read data for this chunk
	data   = reader.read(t1, t2)
	if data is None:
		print("Write %s" % ename)
		utils.touch(ename)
	else:
		print("Write %s" % oname)
		bunch.write(oname, data)
