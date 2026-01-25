// RetailRocket 推荐系统 - 公共JS函数

// 全局状态
const AppState = {
    categoryTree: [],
    currentUserId: null,
    systemReady: false
};

// 初始化系统
async function initSystem() {
    try {
        const initRes = await fetch('/api/init');
        const initData = await initRes.json();
        AppState.currentUserId = initData.user_id;
        AppState.systemReady = true;
        
        // 更新状态栏
        const userIdEl = document.getElementById('user-id');
        if (userIdEl) {
            const userLabel = (!initData.user_id || initData.user_id === 'guest') ? '游客' : initData.user_id;
            userIdEl.innerText = userLabel;
        }
        
        const statusEl = document.getElementById('system-status');
        if (statusEl) {
            statusEl.innerText = "系统就绪";
        }
        
        return initData;
    } catch (e) {
        console.error("系统初始化失败:", e);
        throw e;
    }
}

// 加载类目树
async function loadCategories() {
    try {
        const catRes = await fetch('/api/categories');
        AppState.categoryTree = await catRes.json();
        return AppState.categoryTree;
    } catch (e) {
        console.error("加载类目失败:", e);
        throw e;
    }
}

// 隐藏加载动画
function hideLoader() {
    const loader = document.getElementById('loader');
    if (loader) {
        loader.classList.add('hidden');
    }
}

// 显示加载动画
function showLoader(message = '加载中...') {
    const loader = document.getElementById('loader');
    if (loader) {
        loader.innerHTML = message;
        loader.classList.remove('hidden');
    }
}

// 格式化商品信息
function formatItemMeta(item) {
    if (!item) return '';
    const cat = item.category !== null ? item.category : 'NA';
    const parent = item.parent !== null ? item.parent : 'NA';
    return `(类目: ${cat}, 父类: ${parent})`;
}

// 渲染推荐结果
function renderModelResult(name, key, resultData) {
    const reasonDiv = document.getElementById(`reason-${key}`);
    const listDiv = document.getElementById(`list-${key}`);
    
    if (!reasonDiv || !listDiv) return;
    
    reasonDiv.innerText = resultData.reason || '';
    listDiv.innerHTML = '';

    if (!resultData.recs || resultData.recs.length === 0) {
        listDiv.innerHTML = '<div style="padding:10px; color:#999;">无推荐结果</div>';
        return;
    }

    resultData.recs.forEach(item => {
        const row = document.createElement('div');
        row.className = 'rec-item';
        row.innerHTML = `
            <div class="rec-id">Item ${item.id}</div>
            <div class="rec-meta">
                Cat: ${item.category || 'NA'} <br>
                Parent: ${item.parent || 'NA'}
            </div>
        `;
        listDiv.appendChild(row);
    });
}

// 显示错误信息
function showError(message) {
    alert(message);
}

// 导出到全局
window.AppState = AppState;
window.initSystem = initSystem;
window.loadCategories = loadCategories;
window.hideLoader = hideLoader;
window.showLoader = showLoader;
window.formatItemMeta = formatItemMeta;
window.renderModelResult = renderModelResult;
window.showError = showError;
