//! MJCF 에 필요한 만큼의 XML 파서: 요소 · 속성 · 주석 · 선언. 텍스트 노드는 버린다.

#[derive(Clone, Debug, Default)]
pub struct Element {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Element>,
}

impl Element {
    pub fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
    }
}

pub fn parse(src: &str) -> Result<Element, String> {
    let b = src.as_bytes();
    let mut p = 0usize;
    let mut stack: Vec<Element> = vec![Element { name: "#doc".into(), ..Default::default() }];
    while p < b.len() {
        if b[p] != b'<' {
            p += 1;
            continue;
        }
        if src[p..].starts_with("<!--") {
            p = src[p..].find("-->").map(|i| p + i + 3).ok_or("주석이 닫히지 않음")?;
            continue;
        }
        if src[p..].starts_with("<?") || src[p..].starts_with("<!") {
            p = src[p..].find('>').map(|i| p + i + 1).ok_or("선언이 닫히지 않음")?;
            continue;
        }
        if src[p..].starts_with("</") {
            let e = src[p..].find('>').map(|i| p + i).ok_or("닫는 태그 오류")?;
            let name = src[p + 2..e].trim();
            let el = stack.pop().ok_or("짝 없는 닫는 태그")?;
            if el.name != name {
                return Err(format!("태그 불일치: <{}> </{}>", el.name, name));
            }
            stack.last_mut().ok_or("문서 끝 오류")?.children.push(el);
            p = e + 1;
            continue;
        }
        // 여는 태그
        p += 1;
        let s = p;
        while p < b.len() && !b[p].is_ascii_whitespace() && b[p] != b'>' && b[p] != b'/' {
            p += 1;
        }
        let mut el = Element { name: src[s..p].to_string(), ..Default::default() };
        let mut selfclose = false;
        loop {
            while p < b.len() && b[p].is_ascii_whitespace() {
                p += 1;
            }
            if p >= b.len() {
                return Err("태그가 닫히지 않음".into());
            }
            if b[p] == b'/' {
                selfclose = true;
                p += 1;
                continue;
            }
            if b[p] == b'>' {
                p += 1;
                break;
            }
            let ks = p;
            while p < b.len() && b[p] != b'=' && !b[p].is_ascii_whitespace() {
                p += 1;
            }
            let key = src[ks..p].to_string();
            while p < b.len() && (b[p].is_ascii_whitespace() || b[p] == b'=') {
                p += 1;
            }
            let q = b[p];
            if q != b'"' && q != b'\'' {
                return Err(format!("속성 {key} 값에 따옴표 없음"));
            }
            p += 1;
            let vs = p;
            while p < b.len() && b[p] != q {
                p += 1;
            }
            let val = unescape(&src[vs..p]);
            p += 1;
            el.attrs.push((key, val));
        }
        if selfclose {
            stack.last_mut().unwrap().children.push(el);
        } else {
            stack.push(el);
        }
    }
    let mut doc = stack.pop().ok_or("빈 문서")?;
    if !stack.is_empty() {
        return Err(format!("닫히지 않은 요소 <{}>", doc.name));
    }
    doc.children.pop().ok_or_else(|| "최상위 요소 없음".to_string())
}

fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}
