"""Two selections per group. The second can ignore what the first already explains."""
from grouped_layers import GroupedLayers
from pursuit import parse_style, pursue


class PursuitLayers(GroupedLayers):
    def install_grouped(self, *, groups, style, feature, balance, weight):
        parse_style(style)
        if feature!='plain' or weight!='soft':
            raise ValueError('Only soft weights and a common hidden input have been audited')
        super().install_grouped(groups=groups, style='top', feature=feature,
                                balance=balance, weight=weight)
        self.pursuit_style=style
        self.fair_style=style
        return self

    def _route_detailed(self, key, moe_idx):
        if type(moe_idx) is not int or not 0<=moe_idx<len(self.intra_layers):
            raise ValueError(moe_idx)
        bias=self.intra_bias[moe_idx] if self.fair_balance=='bal' else None
        return pursue(key,self.intra_routers[moe_idx].weight,bias,self.pursuit_style)

