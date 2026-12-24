/*
 * Typeset math after instant navigation.
 *
 * MathJax typesets the page which is open when it loads. With instant
 * navigation, following a link replaces the content without loading the page,
 * so MathJax needs to be called for the new content.
 *
 * SPDX-FileCopyrightText: 2026 GRASS Development Team
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

document$.subscribe(() => {
    // A page opened before MathJax is ready is typeset when MathJax starts.
    if (!window.MathJax?.typesetPromise) {
        return;
    }
    MathJax.startup.promise = MathJax.startup.promise.then(() => {
        // Resetting the styles would break math which is already typeset.
        if (document.querySelector("mjx-container")) {
            return;
        }
        // The navigation removed the styles which MathJax added to the page.
        MathJax.startup.output.clearCache();
        // Forget the formulas and the equation labels of the previous page.
        MathJax.typesetClear();
        MathJax.texReset();
        return MathJax.typesetPromise();
    });
});
