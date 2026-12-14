const {setTimeout: delay} = require('node:timers/promises');
const path = require('node:path');

// Keep the page's real CSP active. Playwright's waitForFunction polls via in-page eval.
async function waitForPageState(page, predicate, arg, timeout = 6000) {
    const deadline = Date.now() + timeout;
    do {
        if (await page.evaluate(predicate, arg)) return;
        await delay(50);
    } while (Date.now() < deadline);
    throw new Error(`Page state did not match within ${timeout} ms: ${predicate}`);
}

async function screenshot(page, name, root = process.env.NEUROEI_QA_SCREENSHOTS) {
    if (!root) return;
    await page.screenshot({
        path: path.join(root, name+'.png'), timeout: 5000,
        mask: [page.locator('input[type="password"]:visible, #deepseek-key:visible, #feishu-app-secret:visible, #authorization-code:visible')]
    });
}

async function failureScreenshot(page, name) {
    try {
        if (page && !page.isClosed()) await screenshot(page, name+'-failed-'+page.viewportSize().width);
    } catch (error) {
        // A navigation or disconnected page must not replace the original assertion.
        console.warn('Could not capture failure screenshot:', error.name);
    }
}

module.exports = {waitForPageState, screenshot, failureScreenshot};
