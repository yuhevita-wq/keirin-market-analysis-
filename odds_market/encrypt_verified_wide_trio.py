"""Encrypt verified monthly research odds without putting a private key on a runner."""
import csv,gzip,hashlib,io,json,os,subprocess,tempfile
from pathlib import Path
from odds_market import collect_monthly_wide_trio as m

EXPECTED="f720617240544e154d14d3ecef8c17730c97c49f2dcfe62a04bd9b71f37ad91f"
MONTHS=[f"{y}-{n:02d}" for y,k in [(2025,12),(2026,10)] for n in range(1,k+1)]
def sha(b):return hashlib.sha256(b).hexdigest()
def command(*args,**kw):return subprocess.check_output(args,**kw)
def main():
    cert=Path("odds_market/vault_public_cert.pem").resolve()
    pub=command("openssl","x509","-in",str(cert),"-pubkey","-noout")
    der=command("openssl","pkey","-pubin","-outform","DER",input=pub)
    if sha(der)!=EXPECTED:raise RuntimeError("unexpected archive public key")
    gh=m.api_session()
    output=Path("encrypted-output");output.mkdir(exist_ok=True)
    audit=Path("encryption-audit");audit.mkdir(exist_ok=True)
    run=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    archive=m.release_for(gh,"encrypted-v1")
    index_release=m.release_for(gh,"index-v1")
    source_assets=m.list_assets(gh,index_release)
    catalogs=sorted((x for x in source_assets.values() if x["name"].startswith("haruq-wide-trio-catalog-") and x["name"].endswith(".json")),key=lambda x:x["id"],reverse=True)
    if not catalogs:raise RuntimeError("source catalog missing")
    catalog=json.loads(m.read_asset(gh,catalogs[0]))
    if catalog["schema"]!="haruq_wide_trio_catalog_v1" or [x["month"] for x in catalog["months"]]!=MONTHS:
        raise RuntimeError("unexpected catalog scope")
    if catalog["totals"]!={"complete_races":44430,"remaining_failures":1795,"wide_rows":975024,"trio_rows":1705288}:
        raise RuntimeError("source catalog counts changed")
    # A temporary verification recipient permits round-trip checks on actual data
    # without access to the permanent decryption key. Destroy its key after use.
    records=[]
    seen=set()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);tmp.chmod(0o700)
        verify_key=tmp/"verification-key.pem";verify_cert=tmp/"verification-cert.pem"
        subprocess.run(["openssl","req","-x509","-newkey","rsa:3072","-nodes","-sha256","-days","1",
                        "-subj","/CN=Temporary archive verification","-keyout",str(verify_key),"-out",str(verify_cert)],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
        verify_key.chmod(0o600)
        for record in catalog["months"]:
            month=record["month"]
            release=m.release_for(gh,month)
            if release["id"]!=record["draft_release_id"]:raise RuntimeError("source release mismatch")
            checked=m.prior_month(gh,release,month,tmp)
            if not checked or checked["month_sha256"]!=record["month_sha256"]:raise RuntimeError("source month validation failed "+month)
            asset=m.list_assets(gh,release)[record["month_asset"]]
            raw=m.read_asset(gh,asset)
            if sha(raw)!=record["month_sha256"]:raise RuntimeError("source checksum mismatch")
            with gzip.open(io.BytesIO(raw),"rt",encoding="utf-8",newline="") as f:
                ids={r["race_id"] for r in csv.DictReader(f)}
            if seen.intersection(ids) or len(ids)!=record["complete_races"]:raise RuntimeError("race count mismatch")
            seen.update(ids)
            plain=tmp/"month.csv.gz";plain.write_bytes(raw);plain.chmod(0o600)
            target=output/f"wide-trio-{month}-{run}.csv.gz.p7m"
            subprocess.run(["openssl","cms","-encrypt","-binary","-aes-256-gcm","-in",str(plain),"-outform","DER","-out",str(target),str(cert),str(verify_cert)],check=True)
            decoded=command("openssl","cms","-decrypt","-binary","-inform","DER","-in",str(target),"-recip",str(verify_cert),"-inkey",str(verify_key))
            if sha(decoded)!=sha(raw):raise RuntimeError("actual month round-trip failed "+month)
            # The encrypted object contains both the permanent recipient and a temporary
            # verification recipient; no temporary private key is saved or uploaded.
            m.upload(gh,archive,target)
            m.download_verified(gh,archive,target)
            enc_asset=m.list_assets(gh,archive)[target.name]
            records.append({**record,"ciphertext_asset":target.name,"ciphertext_asset_id":enc_asset["id"],"ciphertext_sha256":sha(target.read_bytes()),"ciphertext_bytes":target.stat().st_size,"plaintext_sha256":sha(raw),"roundtrip_verified_with_temporary_recipient":True,"ciphertext_storage_readback_verified":True})
            plain.unlink()
            print(month,record["complete_races"],"encrypted and verified",flush=True)
        verify_key.unlink()
    if len(seen)!=44430:raise RuntimeError("final race count mismatch")
    manifest={"schema":"haruq_encrypted_wide_trio_v1","scope":catalog["scope"],"price_phase":"final",
              "archive_release_id":archive["id"],"public_key_spki_sha256":EXPECTED,"cipher":"CMS AES-256-GCM DER",
              "source_catalog_asset_id":catalogs[0]["id"],"source_plaintext_retained":True,
              "temporary_verification_key_destroyed":True,"totals":catalog["totals"],"months":records}
    path=output/f"haruq-encrypted-index-{run}.json"
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    m.upload(gh,archive,path);m.download_verified(gh,archive,path)
    (audit/"index.json").write_bytes(path.read_bytes())
    # Encrypt a non-sensitive probe with the permanent recipient only; make
    # the tiny ciphertext available for independent local key validation.
    probe=command("openssl","cms","-encrypt","-binary","-aes-256-gcm","-outform","DER",str(cert),input=b"haruq-wide-trio-archive-test-v1\n")
    import base64
    (audit/"probe.b64").write_text(base64.b64encode(probe).decode(),encoding="ascii")
    print("ARCHIVE_PROBE_BASE64",base64.b64encode(probe).decode(),flush=True)
    print(json.dumps({"archive_release_id":archive["id"],"index_asset":path.name,"months":len(records),"totals":catalog["totals"]},ensure_ascii=False),flush=True)
    with open(os.environ["GITHUB_STEP_SUMMARY"],"a",encoding="utf-8") as f:
        f.write(f"Encrypted months: {len(records)} / races: {len(seen)}\n\nDraft archive release: {archive['id']}\n\nIndex: {path.name}\n\nSource plaintext retained; never publish this release.\n")
if __name__=="__main__":main()
