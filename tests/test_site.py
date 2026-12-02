from ritual_mapper.site import breakable, rubric_html

V2 = ("repetitiveness: for, same steps; decision: against, reviewing receipts; data: for, ids; "
      "systems: mixed, some UI; exceptions: against, view_receipt repeated in 32% of sessions. "
      "Score: 5 - 2 against - 1 x 0.5 mixed = 2.5 -> 3.")


def test_rubric_rationale_renders_one_row_per_factor():
    out = rubric_html(V2)
    assert out.count("<div><b>") == 5
    assert '<span class="v-against">against</span> · reviewing receipts</div>' in out
    assert "Score: 5 - 2 against - 1 x 0.5 mixed = 2.5 -&gt; 3</div>" in out


def test_other_rationales_stay_plain_and_escaped():
    assert rubric_html("mock <labeller>") == '<p class="stats">mock &lt;labeller&gt;</p>'


def test_names_wrap_only_at_underscores():
    assert breakable("a_b<c") == "a_<wbr>b&lt;c"
