document.addEventListener("DOMContentLoaded", () => {
    const queryInput = document.getElementById("query");
    const modelSelect = document.getElementById("model");
    const searchBtn = document.getElementById("searchBtn");
    
    const resultsEl = document.getElementById("results");
    const emptyEl = document.getElementById("empty");
    const resultsHeader = document.getElementById("resultsHeader");
    const rcount = document.getElementById("rcount");
    const rmodel = document.getElementById("rmodel");
    const notesEl = document.getElementById("notes");
    
    const llmSummaryBox = document.getElementById("llmSummaryBox");
    const llmSummaryText = document.getElementById("llmSummaryText");
    
    const finalQueryDisplay = document.getElementById("finalQueryDisplay");
    const finalQueryText = document.getElementById("finalQueryText");
    
    const template = document.getElementById("resultTpl");

    // Helper: Escapes text to prevent HTML injection
    function escapeHtml(unsafe) {
        return (unsafe || "").toString()
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    // Helper: Renders the spelling/abbreviation hint pills
    function renderNotes(pq, notes) {
        if (notes && notes.length > 0) {
            notesEl.innerHTML = notes.map(n => `<span class="hint-pill">${escapeHtml(n)}</span>`).join(" ");
            notesEl.classList.remove("hidden");
            notesEl.style.display = "flex";
        } else {
            notesEl.classList.add("hidden");
            notesEl.style.display = "none";
        }
    }

    // Helper: Renders the actual document snippets
    function renderResults(results, modelName) {
        resultsEl.innerHTML = "";
        rcount.textContent = `${results.length} results`;
        rmodel.textContent = modelName;
        resultsHeader.classList.remove("hidden");
        resultsHeader.style.display = "flex";

        results.forEach(res => {
            const clone = template.content.cloneNode(true);
            clone.querySelector(".result__rank").textContent = `#${res.rank}`;
            clone.querySelector(".result__theme").textContent = res.theme;
            clone.querySelector(".result__type").textContent = res.type;
            clone.querySelector(".result__score").textContent = `Score: ${res.score}`;
            
            const titleEl = clone.querySelector(".result__title a");
            titleEl.textContent = res.title;
            if (res.link) titleEl.href = res.link;
            
            clone.querySelector(".result__snippet").textContent = res.snippet;
            
            const linkEl = clone.querySelector(".result__link");
            if (res.link) {
                linkEl.textContent = res.link;
                linkEl.href = res.link;
            } else {
                linkEl.style.display = "none";
            }
            
            resultsEl.appendChild(clone);
        });
    }

    // Main Search Function
    async function runSearch() {
        const query = queryInput.value.trim();
        const model = modelSelect.value;
        
        if (!query) {
            queryInput.focus();
            return;
        }
        
        searchBtn.textContent = "…";
        searchBtn.disabled = true;
        emptyEl.style.display = "none";
        
        try {
            const resp = await fetch("/search", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query, model, top_k: 10 }),
            });
            
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();

            // 1. Render LLM Summary
            if (data.llm_summary && llmSummaryBox && llmSummaryText) {
                llmSummaryText.textContent = data.llm_summary;
                llmSummaryBox.classList.remove("hidden");
                llmSummaryBox.style.display = "block";
            } else if (llmSummaryBox) {
                llmSummaryBox.classList.add("hidden");
                llmSummaryBox.style.display = "none";
            }

            // 2. Render Final Executed Query
            if (data.processed_query && data.processed_query.expanded && finalQueryDisplay && finalQueryText) {
                finalQueryText.textContent = data.processed_query.expanded;
                finalQueryDisplay.classList.remove("hidden");
                finalQueryDisplay.style.display = "block";
            } else if (finalQueryDisplay) {
                finalQueryDisplay.classList.add("hidden");
                finalQueryDisplay.style.display = "none";
            }

            // 3. Render Query Notes and Top 10 Results
            renderNotes(data.processed_query, data.notes);
            renderResults(data.results, data.model_name);
            
        } catch (e) {
            notesEl.classList.remove("hidden");
            notesEl.style.display = "flex";
            notesEl.innerHTML = `<span style="color: #d32f2f;"><b>Error:</b> ${escapeHtml(e.message)}</span>`;
            
            resultsHeader.classList.add("hidden");
            resultsHeader.style.display = "none";
            resultsEl.innerHTML = "";
        } finally {
            searchBtn.textContent = "Search";
            searchBtn.disabled = false;
        }
    }

    // Event Listeners
    searchBtn.addEventListener("click", runSearch);
    queryInput.addEventListener("keypress", (e) => {
        if (e.key === "Enter") runSearch();
    });
});