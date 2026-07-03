/* ═══════════════════════════════════════════════════════════════════════
   AutoValuate v2 — Frontend Logic
   Handles form interactions, API calls, model comparison, animations
   Best Model: Random Forest (pre-trained)
   ═══════════════════════════════════════════════════════════════════════ */

document.addEventListener("DOMContentLoaded", () => {
    // ── State ──────────────────────────────────────────────────────────
    let allCarModels = [];
    let optionsData = null;

    // ── DOM References ────────────────────────────────────────────────
    const form = document.getElementById("prediction-form");
    const predictBtn = document.getElementById("predict-btn");
    const resultsPanel = document.getElementById("results-panel");
    const resetBtn = document.getElementById("reset-btn");
    const carModelSearch = document.getElementById("car_model_search");
    const carModelHidden = document.getElementById("car_model");
    const carModelDropdown = document.getElementById("car_model_dropdown");

    // ══════════════════════════════════════════════════════════════════
    // 1. LOAD OPTIONS FROM BACKEND
    // ══════════════════════════════════════════════════════════════════
    async function loadOptions() {
        try {
            const res = await fetch("/api/options");
            const data = await res.json();
            optionsData = data;

            // Car models
            allCarModels = data.car_models || [];

            // Populate select dropdowns
            populateSelect("fuel_type", data.fuel_types || []);
            populateSelect("transmission", data.transmissions || []);
            populateSelect("seat", data.seats || [], formatSeat);
            populateSelect("owner_type", data.owner_types || [], formatOwner);

            // Hints
            if (data.year_range) {
                document.getElementById("year-hint").textContent =
                    `Range: ${data.year_range[0]} – ${data.year_range[1]}`;
            }
            if (data.mileage_range) {
                document.getElementById("mileage-hint").textContent =
                    `Typical: 0 – ${Number(data.mileage_range[1]).toLocaleString()} km`;
            }
            if (data.engine_range) {
                document.getElementById("engine-hint").textContent =
                    `Range: ${data.engine_range[0]}L – ${data.engine_range[1]}L`;
            }

            // Enable submit button
            predictBtn.disabled = false;

            // Populate hero stats
            if (data.dataset_stats) {
                animateNumber("stat-models", data.dataset_stats.total_models, "");
                animateNumber("stat-samples", data.dataset_stats.total_clean, "");
            }
            if (data.metrics) {
                animateNumber("stat-accuracy", data.metrics.r2, "");
            }

            // Populate metrics section
            if (data.metrics) {
                populateMetrics(data.metrics);
            }

            // Populate feature importance
            if (data.feature_importance) {
                populateFeatureImportance(data.feature_importance);
            }

            // Populate model comparison
            if (data.all_models_metrics) {
                //populateModelComparison(data.all_models_metrics);
                const rfOnly = data.all_models_metrics.filter(m => m.name === "Random Forest");
                populateModelComparison(rfOnly);
            }
        } catch (err) {
            console.error("Failed to load options:", err);
            predictBtn.textContent = "Server unavailable";
        }
    }

    function populateSelect(id, values, formatter) {
        const select = document.getElementById(id);
        values.forEach((v) => {
            const opt = document.createElement("option");
            opt.value = v;
            opt.textContent = formatter ? formatter(v) : v;
            select.appendChild(opt);
        });
    }

    function formatSeat(val) {
        return `${val} Seat${val === "1" ? "" : "s"}`;
    }

    function formatOwner(val) {
        const suffixes = { "1": "st", "2": "nd", "3": "rd" };
        return `${val}${suffixes[val] || "th"} Owner`;
    }

    // ══════════════════════════════════════════════════════════════════
    // 2. SEARCHABLE CAR MODEL DROPDOWN
    // ══════════════════════════════════════════════════════════════════
    let dropdownIndex = -1;

    carModelSearch.addEventListener("input", () => {
        const query = carModelSearch.value.trim().toLowerCase();
        carModelHidden.value = "";
        dropdownIndex = -1;

        if (query.length < 1) {
            carModelDropdown.classList.add("hidden");
            return;
        }

        const matches = allCarModels
            .filter((m) => m.toLowerCase().includes(query))
            .slice(0, 50);

        if (matches.length === 0) {
            carModelDropdown.innerHTML =
                '<div class="dropdown-item" style="color:var(--text-muted);cursor:default">No matches found</div>';
        } else {
            carModelDropdown.innerHTML = matches
                .map((m) => {
                    const highlighted = highlightMatch(m, query);
                    return `<div class="dropdown-item" data-value="${escapeHtml(m)}">${highlighted}</div>`;
                })
                .join("");
        }

        carModelDropdown.classList.remove("hidden");
    });

    carModelSearch.addEventListener("focus", () => {
        if (carModelSearch.value.trim().length >= 1) {
            carModelSearch.dispatchEvent(new Event("input"));
        }
    });

    carModelDropdown.addEventListener("click", (e) => {
        const item = e.target.closest(".dropdown-item");
        if (item && item.dataset.value) {
            selectCarModel(item.dataset.value);
        }
    });

    carModelSearch.addEventListener("keydown", (e) => {
        const items = carModelDropdown.querySelectorAll(".dropdown-item[data-value]");
        if (!items.length) return;

        if (e.key === "ArrowDown") {
            e.preventDefault();
            dropdownIndex = Math.min(dropdownIndex + 1, items.length - 1);
            updateDropdownActive(items);
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            dropdownIndex = Math.max(dropdownIndex - 1, 0);
            updateDropdownActive(items);
        } else if (e.key === "Enter") {
            e.preventDefault();
            if (dropdownIndex >= 0 && items[dropdownIndex]) {
                selectCarModel(items[dropdownIndex].dataset.value);
            }
        } else if (e.key === "Escape") {
            carModelDropdown.classList.add("hidden");
        }
    });

    document.addEventListener("click", (e) => {
        if (!carModelSearch.contains(e.target) && !carModelDropdown.contains(e.target)) {
            carModelDropdown.classList.add("hidden");
        }
    });

    function selectCarModel(value) {
        carModelSearch.value = value;
        carModelHidden.value = value;
        carModelDropdown.classList.add("hidden");
        dropdownIndex = -1;
    }

    function updateDropdownActive(items) {
        items.forEach((item, i) => {
            item.classList.toggle("active", i === dropdownIndex);
        });
        if (items[dropdownIndex]) {
            items[dropdownIndex].scrollIntoView({ block: "nearest" });
        }
    }

    function highlightMatch(text, query) {
        const idx = text.toLowerCase().indexOf(query);
        if (idx === -1) return escapeHtml(text);
        return (
            escapeHtml(text.slice(0, idx)) +
            "<mark>" + escapeHtml(text.slice(idx, idx + query.length)) + "</mark>" +
            escapeHtml(text.slice(idx + query.length))
        );
    }

    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    // ══════════════════════════════════════════════════════════════════
    // 3. FORM SUBMISSION & PREDICTION
    // ══════════════════════════════════════════════════════════════════
    form.addEventListener("submit", async (e) => {
        e.preventDefault();

        if (!carModelHidden.value) {
            carModelSearch.focus();
            carModelSearch.style.borderColor = "#ef4444";
            setTimeout(() => (carModelSearch.style.borderColor = ""), 2000);
            return;
        }

        // Collect form data
        const payload = {
            car_model: carModelHidden.value,
            year: document.getElementById("year").value,
            fuel_type: document.getElementById("fuel_type").value,
            transmission: document.getElementById("transmission").value,
            mileage: document.getElementById("mileage").value,
            engine: document.getElementById("engine").value,
            seat: document.getElementById("seat").value,
            owner_type: document.getElementById("owner_type").value,
        };

        // UI loading state
        predictBtn.classList.add("loading");
        predictBtn.disabled = true;

        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await res.json();

            if (data.success) {
                showResults(data, payload);
            } else {
                alert("Prediction error: " + (data.error || "Unknown error"));
            }
        } catch (err) {
            alert("Network error: " + err.message);
        } finally {
            predictBtn.classList.remove("loading");
            predictBtn.disabled = false;
        }
    });

    function showResults(data, payload) {
        // Animate price counter
        const priceEl = document.getElementById("results-price");
        animatePrice(priceEl, data.predicted_price);

        // Car name
        document.getElementById("results-car").textContent = payload.car_model;

        // Model badge
        const modelBadge = document.getElementById("results-model-badge");
        if (modelBadge && data.model_used) {
            modelBadge.querySelector("span").textContent = `Predicted by ${data.model_used}`;
        }

        // Detail chips
        const details = document.getElementById("results-details");
        details.innerHTML = `
            <div class="detail-chip"><span>Year</span><strong>${payload.year}</strong></div>
            <div class="detail-chip"><span>Fuel</span><strong>${payload.fuel_type}</strong></div>
            <div class="detail-chip"><span>Trans.</span><strong>${payload.transmission}</strong></div>
            <div class="detail-chip"><span>Mileage</span><strong>${Number(payload.mileage).toLocaleString()} km</strong></div>
            <div class="detail-chip"><span>Engine</span><strong>${payload.engine}L</strong></div>
            <div class="detail-chip"><span>Seats</span><strong>${payload.seat}</strong></div>
            <div class="detail-chip"><span>Owner</span><strong>${formatOwner(payload.owner_type)}</strong></div>
        `;

        // Show results panel
        resultsPanel.classList.remove("hidden");

        // Scroll to results
        resultsPanel.scrollIntoView({ behavior: "smooth", block: "center" });
    }

    function animatePrice(el, targetPrice) {
        const duration = 1200;
        const start = performance.now();
        const startVal = 0;

        function update(now) {
            const elapsed = now - start;
            const progress = Math.min(elapsed / duration, 1);
            // ease-out cubic
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = startVal + (targetPrice - startVal) * eased;
            el.textContent = `RM ${current.toLocaleString("en-MY", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
            if (progress < 1) requestAnimationFrame(update);
        }
        requestAnimationFrame(update);
    }

    // Reset
    resetBtn.addEventListener("click", () => {
        resultsPanel.classList.add("hidden");
        form.reset();
        carModelHidden.value = "";
        carModelSearch.value = "";
        document.getElementById("predict").scrollIntoView({ behavior: "smooth" });
    });

    // ══════════════════════════════════════════════════════════════════
    // 4. MODEL COMPARISON SECTION
    // ══════════════════════════════════════════════════════════════════
    function populateModelComparison(models) {
        const container = document.getElementById("comparison-grid");
        if (!container || !models.length) return;

        // Models are pre-sorted by accuracy (descending)
        const barClasses = ["bar-rf", "bar-xgb", "bar-gb"];
        const rankClasses = ["rank-1", "rank-2", "rank-3"];
        const maxAccuracy = Math.max(...models.map(m => m.accuracy));

        container.innerHTML = models.map((m, i) => {
            const isBest = i === 0;
            const rankNum = i + 1;
            const accWidth = ((m.accuracy / maxAccuracy) * 100).toFixed(1);

            return `
                <div class="comparison-card ${isBest ? 'is-best' : ''}">
                    <div class="comparison-rank ${rankClasses[i] || 'rank-3'}">#${rankNum}</div>
                    ${isBest ? `
                        <div class="comparison-best-badge">
                            <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
                            Best Model
                        </div>
                    ` : ''}
                    <div class="comparison-name">${escapeHtml(m.name)}</div>
                    <div class="comparison-metrics">
                        <div class="comparison-metric">
                            <span class="comparison-metric-label">R² Score</span>
                            <span class="comparison-metric-value">${m.r2.toFixed(4)}</span>
                        </div>
                        <div class="comparison-metric">
                            <span class="comparison-metric-label">Accuracy</span>
                            <span class="comparison-metric-value">${m.accuracy.toFixed(2)}%</span>
                        </div>
                        <div class="comparison-metric">
                            <span class="comparison-metric-label">MAE (RM)</span>
                            <span class="comparison-metric-value">RM ${m.mae.toLocaleString()}</span>
                        </div>
                    </div>
                    <div class="comparison-bar-container">
                        <div class="comparison-bar-label">Relative Accuracy</div>
                        <div class="comparison-bar-track">
                            <div class="comparison-bar-fill ${barClasses[i] || 'bar-gb'}" data-width="${accWidth}%" style="width:0%"></div>
                        </div>
                    </div>
                </div>
            `;
        }).join("");

        // Animate bars on scroll
        observeElement(container, () => {
            container.querySelectorAll(".comparison-bar-fill").forEach((bar) => {
                bar.style.width = bar.dataset.width;
            });
        });
    }

    // ══════════════════════════════════════════════════════════════════
    // 5. METRICS SECTION
    // ══════════════════════════════════════════════════════════════════
    function populateMetrics(metrics) {
        document.getElementById("metric-r2").textContent = metrics.r2.toFixed(4);
        document.getElementById("metric-accuracy").textContent = metrics.accuracy.toFixed(2) + "%";
        document.getElementById("metric-mae").textContent = "RM " + metrics.mae.toLocaleString();

        // Animate bars on scroll
        observeElement(document.querySelector(".metrics-grid"), () => {
            document.getElementById("r2-bar").style.width = (metrics.r2 * 100) + "%";
            document.getElementById("acc-bar").style.width = metrics.accuracy + "%";
            // MAE bar: inverse (lower is better), cap at 100%
            const maePercent = Math.max(0, Math.min(100, 100 - (metrics.mae / 500)));
            document.getElementById("mae-bar").style.width = maePercent + "%";
        });
    }

    // ══════════════════════════════════════════════════════════════════
    // 6. FEATURE IMPORTANCE CHART
    // ══════════════════════════════════════════════════════════════════
    function populateFeatureImportance(features) {
        const container = document.getElementById("importance-chart");
        const maxImp = Math.max(...features.map((f) => f.importance));

        const featureDisplayNames = {
            "Car Model": "Car Model",
            "Year": "Year",
            "Fuel_Type": "Fuel Type",
            "Transmission": "Transmission",
            "Mileage": "Mileage",
            "Engine": "Engine",
            "Seat": "Seats",
            "Owner_Type": "Owner",
        };

        container.innerHTML = features
            .map((f) => {
                const pct = ((f.importance / maxImp) * 100).toFixed(1);
                const name = featureDisplayNames[f.feature] || f.feature;
                return `
                    <div class="importance-row">
                        <span class="importance-name">${name}</span>
                        <div class="importance-bar-track">
                            <div class="importance-bar-value" data-width="${pct}%" style="width:0%"></div>
                        </div>
                        <span class="importance-pct">${pct}%</span>
                    </div>
                `;
            })
            .join("");

        // Animate on scroll
        observeElement(container, () => {
            container.querySelectorAll(".importance-bar-value").forEach((bar) => {
                bar.style.width = bar.dataset.width;
            });
        });
    }

    // ══════════════════════════════════════════════════════════════════
    // 7. ANIMATED NUMBER COUNTER
    // ══════════════════════════════════════════════════════════════════
    function animateNumber(elementId, target, suffix) {
        const el = document.getElementById(elementId);
        if (!el) return;

        const duration = 1500;
        const start = performance.now();
        const isFloat = !Number.isInteger(target);

        function update(now) {
            const elapsed = now - start;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = target * eased;

            if (isFloat) {
                el.textContent = current.toFixed(4) + suffix;
            } else {
                el.textContent = Math.round(current).toLocaleString() + suffix;
            }

            if (progress < 1) requestAnimationFrame(update);
        }
        requestAnimationFrame(update);
    }

    // ══════════════════════════════════════════════════════════════════
    // 8. SCROLL EFFECTS
    // ══════════════════════════════════════════════════════════════════
    // Navbar scroll class
    const navbar = document.getElementById("navbar");
    window.addEventListener("scroll", () => {
        navbar.classList.toggle("scrolled", window.scrollY > 60);
    });

    // Intersection Observer for reveal animations
    function observeElement(el, callback, threshold = 0.2) {
        const observer = new IntersectionObserver(
            (entries) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        callback();
                        observer.unobserve(entry.target);
                    }
                });
            },
            { threshold }
        );
        observer.observe(el);
    }

    // Reveal animation for sections
    const revealElements = document.querySelectorAll(".section-header, .predict-form, .metric-card, .step-card, .info-card, .comparison-card");
    const revealObserver = new IntersectionObserver(
        (entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("reveal", "visible");
                    revealObserver.unobserve(entry.target);
                }
            });
        },
        { threshold: 0.15 }
    );
    revealElements.forEach((el) => {
        el.classList.add("reveal");
        revealObserver.observe(el);
    });

    // ══════════════════════════════════════════════════════════════════
    // 9. SMOOTH SCROLL FOR NAV LINKS
    // ══════════════════════════════════════════════════════════════════
    document.querySelectorAll('a[href^="#"]').forEach((link) => {
        link.addEventListener("click", (e) => {
            e.preventDefault();
            const target = document.querySelector(link.getAttribute("href"));
            if (target) {
                target.scrollIntoView({ behavior: "smooth" });
            }
        });
    });

    // ══════════════════════════════════════════════════════════════════
    // 10. ENGINE AUTO-SET FOR EV
    // ══════════════════════════════════════════════════════════════════
    document.getElementById("fuel_type").addEventListener("change", (e) => {
        const engineInput = document.getElementById("engine");
        if (e.target.value === "EV") {
            engineInput.value = "0";
            engineInput.readOnly = true;
            engineInput.style.opacity = "0.5";
        } else {
            engineInput.readOnly = false;
            engineInput.style.opacity = "1";
            if (engineInput.value === "0") engineInput.value = "";
        }
    });

    // ══════════════════════════════════════════════════════════════════
    // 11. INITIALIZE
    // ══════════════════════════════════════════════════════════════════
    loadOptions();
});
