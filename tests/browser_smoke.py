"""Run from project root with both servers running. Optional: pip install playwright; playwright install chromium."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path=os.getenv('CHROMIUM_PATH') or None,args=['--no-sandbox','--disable-dev-shm-usage'])
    page=browser.new_page(viewport={'width':1440,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:5500',wait_until='domcontentloaded');page.get_by_text('Backend online').wait_for(timeout=30000);page.get_by_role('heading',name='Overview',exact=True).wait_for();page.screenshot(path=str(ROOT/'docs'/'dashboard.png'),full_page=True)
    page.locator('.navlink[data-go=upload]').click();page.locator('#file').set_input_files(str(ROOT/'data'/'SYNTHETIC_DEMO.csv'));page.locator('#upload').click();page.get_by_role('heading',name='First 10 rows').wait_for();page.locator('.navlink[data-go=overview]').click();page.get_by_role('heading',name='Overview',exact=True).wait_for();page.reload();page.get_by_text('Backend online').wait_for();page.locator('.navlink[data-go=upload]').click();page.get_by_role('heading',name='First 10 rows').wait_for();page.locator('#sample').click();page.wait_for_timeout(700)
    page.locator('.navlink[data-go=train]').click();page.locator('#trainbtn').click();page.get_by_text('Saved model · complete').wait_for(timeout=60000);page.locator('.navlink[data-go=performance]').click();page.get_by_role('heading',name='Model performance').wait_for();page.locator('.navlink[data-go=predict]').click();page.locator('#example').click();page.locator('#predictbtn').click();page.get_by_text('One-feature-at-a-time',exact=False).wait_for();page.locator('.navlink[data-go=whatif]').click();page.locator('#predictbtn').click();page.get_by_role('heading',name='Hypothetical').wait_for();page.locator('.navlink[data-go=live]').click();page.locator('#startlive').click();page.get_by_text('SIMULATED — running').wait_for();page.locator('#stoplive').click();
    for key in ['quality','signals','explain','baseline','timeline','wellness','drift','experiments','reports','settings']:
        page.locator(f'.navlink[data-go={key}]').click();page.wait_for_timeout(350);assert not page.get_by_role('heading',name='Workspace error').count(),key
    page.locator('#theme').click();assert page.locator('body.dark').count();page.set_viewport_size({'width':390,'height':844});page.locator('#menu').click();page.locator('.navlink[data-go=overview]').click();page.get_by_role('heading',name='Overview',exact=True).wait_for();assert not errors,errors;browser.close();print('Browser smoke passed')
