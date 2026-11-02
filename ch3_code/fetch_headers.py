import json,sys,urllib.request,urllib.parse,io,collections,time
import pydicom
SP=sys.argv[1]; d=json.load(open(SP+'/sts_meta/series.json'))
B='https://services.cancerimagingarchive.net/nbia-api/services/v1/'
def get(u): return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=120).read()
rows=[]
for x in sorted([s for s in d if s['Modality']=='PT'],key=lambda s:s['PatientID']):
    uid=x['SeriesInstanceUID']
    try:
        sops=json.loads(get(B+'getSOPInstanceUIDs?SeriesInstanceUID='+uid+'&format=json'))
        sop=sops[len(sops)//2]['SOPInstanceUID']
        raw=get(B+'getSingleImage?SeriesInstanceUID='+uid+'&SOPInstanceUID='+sop)
        open(f"{SP}/sts_hdr/{x['PatientID']}.dcm",'wb').write(raw)
        h=pydicom.dcmread(io.BytesIO(raw),stop_before_pixels=True,force=True)
        rp=h.get('RadiopharmaceuticalInformationSequence',[None])[0]
        rows.append(dict(pid=x['PatientID'],sw=x.get('SoftwareVersions'),desc=x.get('SeriesDescription'),
            recon=str(h.get('ReconstructionMethod','')),kernel=str(h.get('ConvolutionKernel','')),
            px=str(h.get('PixelSpacing','')),st=str(h.get('SliceThickness','')),units=str(h.get('Units','')),
            corr=str(h.get('CorrectedImage','')),decay=str(h.get('DecayCorrection','')),
            acq=str(h.get('AcquisitionTime','')),inj=str(rp.get('RadiopharmaceuticalStartTime','')) if rp else '',
            dose=str(rp.get('RadionuclideTotalDose','')) if rp else '',wt=str(h.get('PatientWeight','')),
            rows=h.get('Rows'),mfr=str(h.get('Manufacturer',''))))
    except Exception as e:
        rows.append(dict(pid=x['PatientID'],err=repr(e)[:120]))
    time.sleep(0.2)
json.dump(rows,open(SP+'/sts_meta/pet_headers.json','w'),indent=1)
print(len(rows),'rows;',sum('err' in r for r in rows),'errors')
for k in ('recon','kernel','px','st','units','decay','corr','rows'):
    print(k, collections.Counter(r.get(k) for r in rows if 'err' not in r).most_common(6))
print('by sw x recon:',collections.Counter((r.get('sw'),r.get('recon'),r.get('px')) for r in rows if 'err' not in r).most_common(10))
missing=[r['pid'] for r in rows if 'err' not in r and (not r['inj'] or not r['dose'] or not r['wt'])]
print('missing SUV inputs:',missing)
