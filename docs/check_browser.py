"""Optional visual/interaction audit, run with Python Playwright and a Chromium executable."""
from pathlib import Path
import json, os, re, sys
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
if len(sys.argv)!=2:
 raise SystemExit('Usage: python docs/check_browser.py NEW_OUTPUT_DIRECTORY')
out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=False)
url='about:blank'
html=(root/'docs/index.html').read_text()
report={}
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_BIN','/usr/bin/chromium'),args=['--no-sandbox','--disable-dev-shm-usage'])
 for name,size in [('desktop',{'width':1440,'height':1000}),('mobile',{'width':390,'height':844})]:
  ctx=browser.new_context(viewport=size,offline=True,device_scale_factor=1)
  ctx.route('**/*',lambda route: route.abort())
  page=ctx.new_page(); errors=[]; requests=[]
  page.on('pageerror',lambda e: errors.append(str(e)));page.on('request',lambda r: requests.append(r.url))
  page.set_content(html);page.locator('#detail h2').wait_for()
  assert page.locator('#detail h2').inner_text()=='El contrato observacional'
  assert page.locator('#graph .node').count()==42
  assert page.locator('#graph .edge').count()==56
  assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
  page.screenshot(path=str(out/(name+'_initial.png')),full_page=False)
  page.locator('#next').click();assert page.locator('#detail h2').inner_text()=='Suficiencia cuantitativa'
  page.locator('#previous').click();assert page.locator('#detail h2').inner_text()=='El contrato observacional'
  page.locator('#en').click();assert page.locator('#detail h2').inner_text()=='The observation contract';assert page.locator('html').get_attribute('lang')=='en'
  page.locator('#listMode').click();page.locator('#search').fill('Chebyshev');assert page.locator('#list .listitem').count()>=2
  page.locator('#list [data-list=chebyshev]').click();assert page.locator('#detail h2').inner_text()=='Optimal global cubical rate'
  page.locator('#search').fill('');page.locator('#evidenceMode').click();assert page.locator('#list .evidence').count()==22
  page.locator('#mapMode').click();page.locator('#focusNode').click();page.locator('#zoomIn').click();page.locator('#fit').click()
  page.locator('#es').click();assert page.locator('#detail h2').inner_text()=='Tasa cúbica global óptima'
  page.locator('#j').fill('2');page.locator('#s').fill('1');page.locator('#r').fill('1');assert [re.sub(r'[^0-9]','',x) for x in page.locator('#calc b').all_inner_texts()]==['126','67','59','8','20','2592']
  page.locator('#theme').click();assert page.locator('body').get_attribute('class')=='dark';page.locator('#theme').click()
  page.locator('#appendices [data-app=holonomy]').click();assert page.locator('#detail h2').inner_text()=='Holonomía matricial completa'
  page.evaluate("location.hash='lang=en&node=local&mode=guided'");page.wait_for_function("document.querySelector('#detail h2').textContent==='Local directional recovery'");assert page.locator('#detail h2').inner_text()=='Local directional recovery'
  # Verify all 42 nodes in both languages and all 56 edges, plus the 22 computational entries.
  for language in ['en','es']:
   data=page.evaluate('D.nodes.map(n=>({id:n.id,title:n.title["'+language+'"]}))')
   for n in data:
    page.evaluate("hash=>location.hash=hash",'lang='+language+'&node='+n['id']+'&mode=list');page.wait_for_function("title=>document.querySelector('#detail h2').textContent===title",arg=n['title']);assert page.locator('#detail h2').inner_text()==n['title']
  assert not errors,errors
  assert not requests,requests
  report[name]={'viewport':size,'offline':True,'document_delivery':'authored document loaded directly into an offline Chromium page; requests blocked','nodes_tested_per_language':42,'languages':2,'edges':56,'tasks':22,'horizontal_overflow':False,'javascript_errors':errors,'external_requests':[],'interaction_checks':['guided previous/next','language switch','search','index selection','evidence view','zoom/fit','calculator','theme','appendix navigation','deep links']}
  ctx.close()
 browser.close()
(out/'browser-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
