/* Portfolio interactions — intentionally minimal & motion-respectful. */
(function () {
    'use strict';

    var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    /* Nav: shadow on scroll + mobile toggle */
    var nav = document.querySelector('.nav');
    var toggle = document.querySelector('.nav-toggle');
    var links = document.querySelector('.nav-links');

    if (toggle && links) {
        toggle.addEventListener('click', function () {
            var open = links.classList.toggle('open');
            toggle.setAttribute('aria-expanded', String(open));
        });
        links.querySelectorAll('a').forEach(function (a) {
            a.addEventListener('click', function () {
                links.classList.remove('open');
                toggle.setAttribute('aria-expanded', 'false');
            });
        });
    }

    /* Scroll progress + nav state (throttled via rAF) */
    var progress = document.querySelector('.progress');
    var ticking = false;
    function onScroll() {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(function () {
            var y = window.scrollY || 0;
            if (nav) nav.classList.toggle('scrolled', y > 40);
            if (progress) {
                var h = document.documentElement.scrollHeight - window.innerHeight;
                progress.style.width = (h > 0 ? (y / h) * 100 : 0) + '%';
            }
            ticking = false;
        });
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    /* Reveal-on-scroll */
    var revealEls = document.querySelectorAll('.reveal');
    if (reduce || !('IntersectionObserver' in window)) {
        revealEls.forEach(function (el) { el.classList.add('in'); });
    } else {
        var io = new IntersectionObserver(function (entries) {
            entries.forEach(function (e) {
                if (e.isIntersecting) {
                    e.target.classList.add('in');
                    io.unobserve(e.target);
                }
            });
        }, { threshold: 0.12, rootMargin: '0px 0px -8% 0px' });
        revealEls.forEach(function (el) { io.observe(el); });
    }

    /* Count-up for stat numbers (skips if reduced motion) */
    if (!reduce && 'IntersectionObserver' in window) {
        var statObs = new IntersectionObserver(function (entries) {
            entries.forEach(function (e) {
                if (!e.isIntersecting) return;
                var el = e.target;
                var m = el.textContent.trim().match(/^([≈~]?)(\d+(?:\.\d+)?)(.*)$/);
                statObs.unobserve(el);
                if (!m) return;
                var pre = m[1], target = parseFloat(m[2]), suf = m[3];
                if (target < 10) return;
                var cur = 0, step = target / 40;
                var t = setInterval(function () {
                    cur += step;
                    if (cur >= target) { cur = target; clearInterval(t); }
                    el.textContent = pre + Math.floor(cur) + suf;
                }, 25);
            });
        }, { threshold: 0.6 });
        document.querySelectorAll('.stat-number[data-count]').forEach(function (el) { statObs.observe(el); });
    }
})();
